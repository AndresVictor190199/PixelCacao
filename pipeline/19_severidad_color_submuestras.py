"""
19_severidad_color_submuestras.py
==================================
Script INDEPENDIENTE y exploratorio: severidad foliar por color (HSV) usando
UNICA Y ESTRICTAMENTE las mascaras .npz ya validadas del framework.

No importa ningun script numerado del pipeline ni escribe nada fuera de sus
propias carpetas de salida. `rutas.py` se usa solo para saber DONDE estan las
cosas. Se puede borrar sin afectar al framework.

--------------------------------------------------------------------------
CORRECCION RESPECTO A LA VERSION ANTERIOR
--------------------------------------------------------------------------
La version anterior segmentaba la planta con su propio ExG + Otsu sobre la
foto RGB y metia fondo/piso en la mascara. Esa logica se ELIMINO por
completo: aqui no se calcula ninguna mascara (ni umbral, ni morfologia). La
planta la define exclusivamente la capa elegida del .npz de
`salidas/segmentacion/mascaras/` (por defecto `prod_sam2`, la mascara de
PRODUCCION de SAM2 -- la misma que usan los scripts 20 y 21: 89.4 % de
recobrado, ~2 % de fondo; `--capa prod_exg` da 0.005 % de lona y 85.5 %).

--------------------------------------------------------------------------
EL MARCO DE REFERENCIA -- por que hay un paso de registro
--------------------------------------------------------------------------
Las mascaras .npz NO estan en el marco de la foto RGB (5280x3956): estan en
el marco MULTIESPECTRAL (2592x1944), que es donde las guarda el script 12.
La camara RGB y el modulo MS son sensores fisicos distintos, con campo de
vision distinto (escala ~1.5-2.0, rotacion de +-3 grados, ver novena ronda
en CLAUDE.md). Aplicar la matriz booleana directamente sobre la foto RGB
nativa seria recortar pixeles equivocados.

Por eso, para cada toma:
  1. se calcula la homografia MS->RGB con SIFT + RANSAC contra la banda G
     (mismo procedimiento que `11_mascara_rgb.registrar_rgb_a_ms`, copiado
     aqui para mantener el script autonomo -- es geometria, no segmentacion);
  2. se re-muestrea la foto RGB al marco MS (`warpPerspective`), igual que
     hace el script 12 para medir sus mascaras;
  3. sobre ESA imagen, pixel a pixel alineada con la mascara, se aplica la
     capa del .npz tal cual.
Los pixeles del marco MS que caen fuera del campo de vision del RGB (sin
color) se excluyen.

EXCEPCION -- tomas SOLO RGB (Mision 4, 2026-08-04). No tienen `*_MS_G.TIF`, asi
que no hay homografia posible. El script 22 genera su `prod_sam2` con SAM2
DIRECTAMENTE sobre la foto nativa (5280x3956), y aqui se detecta la toma por la
ausencia de banda G: se salta `registrar_rgb_a_ms` y los umbrales HSV se
aplican sobre la foto nativa enmascarada. Consecuencias en el CSV:
  - `Inliers_Registro_RGB_MS` = "RGB Nativo", `Marco_Coordenadas` = RGB_nativo;
  - `S<k>_Centro_X/Y_px` quedan en px NATIVOS del RGB (no comparables con los
    de M1-M3, que estan en px del marco MS);
  - `Radio_Submuestra_px` = radio MS x escala RGB/MS mediana de las homografias
    M1-M3 de esa planta (`ESCALAR_RADIO_RGB_NATIVO`), para cubrir la misma area
    fisica. La mascara de M4 no tiene crecimiento NIR ni filtro de sombra por
    NIR (ver script 22): comparar su severidad en tendencia, no al decimal.

FILTROS ANTIPISO de ubicacion (radio 80): un centro solo es candidato si al
menos el 85 % de su circulo es mascara con V >= 30. Aplica a todas las
misiones y solo a la UBICACION de S1-S4; el nivel 1 no cambia.

--------------------------------------------------------------------------
LIMITACIONES -- leer antes de citar un numero
--------------------------------------------------------------------------
  1. SESGO DE LA MASCARA HACIA LO SANO. La mascara `prod_exg` nace de un
     "exceso de verde": una hoja canela o parda tiene ExG negativo y puede
     quedar FUERA de la mascara (el crecimiento por NIR recupera parte). Ademas
     el filtro de sombra de produccion quita los pixeles mas oscuros. Las dos
     cosas empujan la severidad HACIA ABAJO: el tejido necrotico que no entro
     a la mascara no se cuenta. Para hoja seca, la colorimetria del script 16
     (mascara por tono, acepta verde y senescente) es la referencia adecuada.
     Se puede probar otra capa con `--capa prod_sam2`.
  2. Umbrales HSV HEURISTICOS, no calibrados contra una escala de severidad
     anotada a mano (no existe en el proyecto).
  3. "Necrotico" es el residuo de la particion (lo que no es sano ni
     clorosis): incluye pixel oscuro o pardo. La sombra propia fuerte puede
     caer aqui; revisar los mapas antes de interpretar.
  4. Las submuestras son DIRIGIDAS al dano (ver "Submuestreo dirigido"
     abajo), asi que su severidad esta sesgada hacia arriba POR
     CONSTRUCCION: describe que tan intensa es la lesion donde la hay, no la
     planta. Nunca promediar S1-S4 como estimador de la severidad de la
     planta; para eso esta la Severidad Global (nivel 1).
  5. No reemplaza a GNDVI ni entra a ninguna conclusion del estudio.

--------------------------------------------------------------------------
CALCULO EN DOS NIVELES Y SUBMUESTREO DIRIGIDO
--------------------------------------------------------------------------
  Nivel 1 -- Severidad Global Total = danados en TODA la mascara / pixeles de
    TODA la mascara x 100. Se calcula antes y con independencia de las
    submuestras; no es un promedio. Es lo unico que grafican las figuras.
  Nivel 2 -- Severidad Local = danados dentro del circulo / pixeles de PLANTA
    dentro del circulo x 100. Los pixeles del circulo que caen fuera de la
    mascara (lona, maceta) no son planta y se excluyen del denominador, con
    el mismo criterio que el nivel 1; el CSV guarda ambos conteos
    (`Pixeles_Circulo_Geometrico` y `Pixeles_Totales_Local`).
  Cada numero pasa por una auditoria (`auditar_global`, `auditar_local`,
  `auditar_barras`) que lo recalcula desde las matrices booleanas; cualquier
  discrepancia detiene el script con ErrorAuditoria.

  Detalle del nivel 2:
  Nivel 2 -- Severidad de 4 submuestras circulares ubicadas SOBRE el dano:
    a) se marca el tejido enfermo (clorosis | necrosis) dentro de la mascara;
    b) se convoluciona con un disco del mismo radio que la submuestra: cada
       pixel queda con el numero de pixeles enfermos que tendria un circulo
       centrado en el ("mapa de densidad");
    c) seleccion voraz de picos: S1 es el maximo global, luego se anula un
       entorno de 2 radios alrededor (para que los circulos no se solapen) y
       S2 es el siguiente maximo, etc. El centro siempre cae en la mascara.
  Se prefirio a KMeans porque el centroide de un cluster puede caer sobre
  hoja sana entre dos manchas; el pico de densidad maximiza directamente el
  dano dentro del circulo. Si no queda dano suficiente (planta sana o menos
  de 4 focos), las submuestras restantes se ubican AL AZAR dentro de la
  mascara (semilla fija) y la columna `S<k>_Criterio_Ubicacion` lo indica.

LIMPIEZA: antes de procesar, el script vacia `severidad_color/mapas/`,
`submuestras/`, `tablas/` y `figuras/` (solo esas cuatro carpetas) para que
no queden resultados de corridas anteriores.

Uso (desde `pipeline/`):
    python 19_severidad_color_submuestras.py
    python 19_severidad_color_submuestras.py --capa prod_sam2
    python 19_severidad_color_submuestras.py --solo-visual
    python 19_severidad_color_submuestras.py --solo-severidad --radio 50
"""
import argparse
import glob
import hashlib
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas  # solo para LEER donde estan las carpetas

# --------------------------------------------------------------------------
# CONFIGURACION
# --------------------------------------------------------------------------
CARPETA_NPZ = rutas.segmentacion("mascaras")           # entrada, solo lectura
CARPETA_VISUAL_NPZ = rutas.SALIDAS / "segmentacion_visual"
CARPETA_SALIDA = rutas.SALIDAS / "severidad_color"
CARPETA_TABLAS = CARPETA_SALIDA / "tablas"
CARPETA_MAPAS = CARPETA_SALIDA / "mapas"
CARPETA_SUBMUESTRAS = CARPETA_SALIDA / "submuestras"
CARPETA_FIGURAS = CARPETA_SALIDA / "figuras"

CAPA_DEFAULT = "prod_sam2"         # misma mascara que los scripts de linea base (20, 21)
N_SUBMUESTRAS_DEFAULT = 4
RADIO_SUBMUESTRA_PX_DEFAULT = 80   # px del marco MS (~130-160 px de la foto RGB nativa)
SEMILLA_BASE = 42                  # mismas submuestras en cada corrida

# Filtros ANTIPISO de ubicacion de submuestras: un centro solo es candidato si
# su circulo esta lleno de planta "iluminada" en al menos LLENADO_MIN, contando
# como tal los pixeles de mascara con V >= V_MIN_ANTIPISO. Evita que el circulo
# (de radio 80 ya es grande) caiga sobre tierra de maceta, sombra o borde de
# la mascara. Solo afecta a DONDE se ubican las submuestras; la severidad global
# (nivel 1) no cambia.
V_MIN_ANTIPISO = 30
LLENADO_MIN = 0.85

# Mision 4: solo foto RGB (sin bandas MS, sin homografia). Su mascara esta en el
# marco RGB NATIVO (script 22), asi que el radio se lleva a ese marco con la
# escala RGB/MS medida en las homografias M1-M3 de la MISMA planta: el circulo
# cubre la misma area fisica que en M1-M3. False = radio en px nativos tal cual.
ESCALAR_RADIO_RGB_NATIVO = True
REGISTRO_RGB_NATIVO = "RGB Nativo"   # valor de la columna de inliers cuando no hubo homografia

# Umbrales HSV, convencion OpenCV (H en [0,179] = grados/2; S, V en [0,255]).
# Verde ~120 grados -> H=60; amarillo ~60 grados -> H=30; pardo/naranja H<20.
SANO_H = (35, 85)
SANO_S_MIN = 50
SANO_V_MIN = 40
CLOROSIS_H = (15, 90)
CLOROSIS_S_MIN = 20
CLOROSIS_V_MIN = 40

COLOR_SANO = (40, 160, 40)         # verde
COLOR_CLOROSIS = (235, 205, 40)    # amarillo
COLOR_NECROTICO = (135, 72, 30)    # marron

COLOR_BARRA = "#2a78d6"            # azul validado de la paleta del proyecto
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
REJILLA = "#e4e3df"


# ==========================================================================
# REGISTRO DE ARCHIVOS ESCRITOS (para el reporte final)
# ==========================================================================
ESCRITOS = OrderedDict()           # ruta -> "creado" | "sobrescrito"
CARPETAS_NUEVAS = []
LIMPIADOS = OrderedDict()          # carpeta -> archivos eliminados en la limpieza
AUDITORIA = {"chequeos": 0, "tomas": 0, "submuestras": 0, "barras": 0}

COL_GLOBAL = "Severidad_Global_Total_pct"   # la UNICA columna que grafican las figuras
COL_CAMBIO = "Cambio_vs_M1_pts"             # severidad de la mision - severidad de su M1


def asegurar_carpeta(carpeta):
    if not carpeta.exists():
        CARPETAS_NUEVAS.append(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)


def registrar(ruta, existia):
    ESCRITOS[Path(ruta)] = "sobrescrito" if existia else "creado"


def guardar_cv2(ruta, img):
    existia = ruta.exists()
    if not cv2.imwrite(str(ruta), img):
        sys.exit(f"No se pudo escribir {ruta}")
    registrar(ruta, existia)


def guardar_fig(fig, ruta, dpi, ajustar=False):
    """ajustar=True: el lienzo crece para incluir leyenda y recuadros colocados FUERA de los ejes."""
    existia = ruta.exists()
    fig.savefig(ruta, dpi=dpi, facecolor="white",
                **({"bbox_inches": "tight", "pad_inches": 0.2} if ajustar else {}))
    plt.close(fig)
    registrar(ruta, existia)


# ==========================================================================
# LECTURA DE LAS MASCARAS .NPZ
# ==========================================================================
def cargar_npz(ruta):
    """{capa: matriz booleana (alto, ancho)} desempaquetando np.packbits."""
    z = np.load(ruta)
    if "forma" not in z.files:
        raise ValueError(f"{ruta.name} no tiene clave 'forma'")
    alto, ancho = (int(x) for x in z["forma"])
    n = alto * ancho
    return {k: np.unpackbits(z[k])[:n].astype(bool).reshape(alto, ancho)
            for k in z.files if k != "forma"}


# ==========================================================================
# PARTE 1 -- .npz -> PNG/TIF para verificacion visual
# ==========================================================================
def parte1_visualizar_npz():
    print("\n=== PARTE 1: capas .npz -> PNG/TIF ===")
    archivos = sorted(CARPETA_NPZ.glob("*_mascaras.npz"))
    if not archivos:
        print(f"  [aviso] no hay .npz en {CARPETA_NPZ}, se omite")
        return
    asegurar_carpeta(CARPETA_VISUAL_NPZ)
    for ruta in archivos:
        toma = ruta.stem.replace("_mascaras", "")
        carpeta = CARPETA_VISUAL_NPZ / toma
        asegurar_carpeta(carpeta)
        capas = cargar_npz(ruta)
        for capa, m in capas.items():
            img = m.astype(np.uint8) * 255
            guardar_cv2(carpeta / f"{capa}.png", img)
            guardar_cv2(carpeta / f"{capa}.tif", img)
        print(f"  {toma}: {len(capas)} capas")


# ==========================================================================
# PARTE 2 -- severidad por color sobre la mascara .npz
# ==========================================================================
def listar_tomas():
    """
    [(planta, visita, jpg, banda_g, npz)] emparejando foto RGB con su .npz.

    banda_g = None marca una toma SOLO RGB (Mision 4): no tiene `*_MS_G.TIF`,
    su .npz (script 22) esta en el marco RGB nativo y no se registra.
    """
    tomas = []
    for carpeta_planta in sorted(rutas.DATOS.glob("planta_*")):
        for carpeta_visita in sorted(carpeta_planta.glob("visita_*")):
            planta = carpeta_planta.name
            visita = carpeta_visita.name.replace("visita_", "")
            jpgs = sorted(glob.glob(str(carpeta_visita / "*_D.JPG")))
            gs = sorted(glob.glob(str(carpeta_visita / "*_MS_G.TIF")))
            npz = CARPETA_NPZ / f"{planta}_{visita}_mascaras.npz"
            faltan = [n for n, ok in [("foto RGB *_D.JPG", jpgs), (npz.name, npz.exists())]
                      if not ok]
            if faltan:
                print(f"  [aviso] {planta}_{visita}: falta {', '.join(faltan)}; se omite")
                continue
            tomas.append((planta, visita, Path(jpgs[0]), Path(gs[0]) if gs else None, npz))
    return tomas


def escala_de_homografia(H):
    """Escala lineal RGB/MS de la homografia MS->RGB (parte afin; perspectiva ~2e-5)."""
    return float(np.sqrt(abs(np.linalg.det(H[:2, :2]))) / abs(H[2, 2]))


def preparar_imagen(jpg, banda_g, mascara_npz):
    """
    (rgb_base, mascara, registro, escala, fuera) en el marco de la mascara .npz.

    Con banda G (M1-M3): homografia SIFT+RANSAC y RGB re-muestreado al marco MS,
    igual que siempre. Sin banda G (M4): la mascara ya esta en el marco RGB
    nativo; se usa la foto tal cual, sin homografia (registro = "RGB Nativo").
    """
    rgb = np.array(Image.open(jpg).convert("RGB"))
    if banda_g is None:
        if rgb.shape[:2] != mascara_npz.shape:
            raise ValueError(f"toma solo-RGB: la mascara {mascara_npz.shape} no esta en el marco "
                             f"nativo de la foto {rgb.shape[:2]} (correr el script 22)")
        return rgb, mascara_npz, REGISTRO_RGB_NATIVO, np.nan, 0
    H, inliers = registrar_rgb_a_ms(rgb, tifffile.imread(str(banda_g)))
    rgb_ms = rgb_al_marco_ms(rgb, H, mascara_npz.shape)
    con_color = rgb_ms.sum(2) > 0
    mascara = mascara_npz & con_color          # la MISMA matriz .npz, sin pixeles sin color
    return rgb_ms, mascara, inliers, escala_de_homografia(H), int(mascara_npz.sum() - mascara.sum())


def registrar_rgb_a_ms(rgb, banda_ms, min_inliers=25, nfeatures=6000):
    """
    Homografia MS -> RGB por SIFT + RANSAC contra la banda G.
    Copia de `11_mascara_rgb.registrar_rgb_a_ms` (autonomia del script).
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


def rgb_al_marco_ms(rgb, H, forma):
    alto, ancho = forma
    return cv2.warpPerspective(rgb, H, (ancho, alto),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def clasificar_salud(hsv, mascara):
    """
    Particion exhaustiva y disjunta de `mascara` en sano / clorosis /
    necrotico. Necrotico es el residuo, asi que las tres suman la mascara.
    """
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    sano = (mascara & (h >= SANO_H[0]) & (h <= SANO_H[1])
            & (s >= SANO_S_MIN) & (v >= SANO_V_MIN))
    clorosis = (mascara & ~sano & (h >= CLOROSIS_H[0]) & (h <= CLOROSIS_H[1])
                & (s >= CLOROSIS_S_MIN) & (v >= CLOROSIS_V_MIN))
    necrotico = mascara & ~sano & ~clorosis
    return sano, clorosis, necrotico


def severidad(n_danados, n_total):
    """Severidad (%) = pixeles danados (clorosis + necrosis) / pixeles totales * 100."""
    return float("nan") if n_total == 0 else 100.0 * n_danados / n_total


# ==========================================================================
# AUDITORIA MATEMATICA
# ==========================================================================
class ErrorAuditoria(RuntimeError):
    pass


def verificar(condicion, mensaje):
    AUDITORIA["chequeos"] += 1
    if not condicion:
        raise ErrorAuditoria(mensaje)


def auditar_global(mascara, sano, clorosis, necrotico, n_danados, n_total, sev):
    """
    Nivel 1. Comprueba, sobre las MATRICES (no sobre los conteos ya hechos),
    que la severidad global sale del 100 % de la mascara:
      - las 3 clases son disjuntas y su union es EXACTAMENTE la mascara
        (ningun pixel de planta queda sin clasificar ni se cuenta dos veces);
      - el total es el conteo de la mascara completa;
      - la severidad se recalcula desde cero y coincide bit a bit.
    """
    verificar(not (sano & clorosis).any() and not (sano & necrotico).any()
              and not (clorosis & necrotico).any(), "clases superpuestas")
    verificar(np.array_equal(sano | clorosis | necrotico, mascara),
              "la union de las clases no es la mascara completa")
    verificar(n_total == int(np.count_nonzero(mascara)),
              "el total no es el conteo de la mascara completa")
    danado = (clorosis | necrotico) & mascara
    verificar(n_danados == int(np.count_nonzero(danado)), "conteo de danados inconsistente")
    verificar(sev == 100.0 * np.count_nonzero(danado) / np.count_nonzero(mascara),
              "severidad global no reproducible desde la mascara completa")


def auditar_local(mascara, enfermo, circulo, d, n_danados, n_total, sev_k):
    """Nivel 2. Solo cuentan los pixeles de planta DENTRO del circulo."""
    verificar(not (d & ~mascara).any() and not (d & ~circulo).any(),
              "la submuestra incluye pixeles fuera del circulo o de la mascara")
    verificar(n_total == int(np.count_nonzero(mascara & circulo)), "total local inconsistente")
    verificar(n_danados == int(np.count_nonzero(enfermo & mascara & circulo)),
              "danados locales inconsistentes")
    verificar(0 <= n_danados <= n_total <= int(np.count_nonzero(circulo)),
              "conteos locales fuera de rango")
    verificar(sev_k == 100.0 * n_danados / n_total, "severidad local no reproducible")


def semilla_toma(planta, visita):
    h = hashlib.sha256(f"{planta}_{visita}".encode()).hexdigest()[:8]
    return (int(h, 16) + SEMILLA_BASE) % (2 ** 32)


def kernel_disco(radio):
    d = 2 * radio + 1
    return cv2.circle(np.zeros((d, d), np.float32), (radio, radio), radio, 1.0, -1)


def densidad_enferma(enfermo, radio):
    """Pixeles enfermos que contendria un circulo de `radio` centrado en cada pixel."""
    return cv2.filter2D(enfermo.astype(np.float32), -1, kernel_disco(radio),
                        borderType=cv2.BORDER_CONSTANT)


def llenado_antipiso(mascara, v, radio):
    """Fraccion del circulo centrado en cada pixel que es mascara con V >= V_MIN_ANTIPISO."""
    k = kernel_disco(radio)
    util = (mascara & (v >= V_MIN_ANTIPISO)).astype(np.float32)
    return cv2.filter2D(util, -1, k, borderType=cv2.BORDER_CONSTANT) / float(k.sum())


def elegir_submuestras_dirigidas(mascara, enfermo, n, radio, semilla, min_px_enfermos=None,
                                 apto=None):
    """
    Centros de las n submuestras, dirigidos al tejido enfermo.

    Seleccion voraz de picos del mapa de densidad (ver docstring del modulo):
    maximo global -> se anula un disco de 2 radios alrededor -> siguiente
    maximo. Un pico solo se acepta si su circulo contiene al menos
    `min_px_enfermos` pixeles enfermos (por defecto 1 % del area del circulo),
    para no "dirigir" una submuestra a 3 pixeles sueltos. Lo que falte se
    completa al azar dentro de la mascara, respetando la misma separacion.

    `apto` (bool, filtros antipiso) restringe los centros candidatos, dirigidos
    y al azar. Si ni asi se completan las n, el ultimo recurso es al azar en
    toda la mascara, con criterio "azar_sin_filtro" para que se vea en el CSV.

    Devuelve [(cx, cy, criterio, px_enfermos_en_circulo), ...] con
    criterio = "dirigido", "azar" o "azar_sin_filtro".
    """
    if min_px_enfermos is None:
        min_px_enfermos = max(1, int(0.01 * np.pi * radio ** 2))
    apto = mascara if apto is None else (apto & mascara)
    puntaje = densidad_enferma(enfermo & mascara, radio)
    puntaje[~apto] = -1
    anular = kernel_disco(2 * radio).astype(bool)
    alto, ancho = mascara.shape

    def bloquear(cx, cy):
        r = 2 * radio
        y0, y1 = max(0, cy - r), min(alto, cy + r + 1)
        x0, x1 = max(0, cx - r), min(ancho, cx + r + 1)
        sub = anular[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)]
        puntaje[y0:y1, x0:x1][sub] = -1

    centros = []
    while len(centros) < n:
        idx = int(np.argmax(puntaje))
        cy, cx = divmod(idx, ancho)
        valor = puntaje[cy, cx]
        if valor < min_px_enfermos:
            break
        centros.append((cx, cy, "dirigido", int(round(valor))))
        bloquear(cx, cy)

    # plan de contingencia: al azar dentro de lo apto, fuera de lo ya tomado;
    # ultimo recurso, toda la mascara (criterio "azar_sin_filtro")
    if len(centros) < n:
        rng = np.random.default_rng(semilla)
        for sep, zona, criterio in ((2 * radio, None, "azar"), (radio, apto, "azar"),
                                    (radio, mascara, "azar_sin_filtro"),
                                    (0, mascara, "azar_sin_filtro")):
            libres = np.flatnonzero((puntaje >= 0).ravel()) if zona is None \
                else np.flatnonzero(zona.ravel())
            # submuestreo de candidatos: en el marco nativo de M4 hay millones
            for i in rng.permutation(libres)[:200000]:
                cy, cx = divmod(int(i), ancho)
                if all((cx - a) ** 2 + (cy - b) ** 2 >= sep ** 2 for a, b, *_ in centros):
                    centros.append((cx, cy, criterio, None))
                    if len(centros) == n:
                        return centros
                    if zona is None:
                        bloquear(cx, cy)
            if len(centros) == n:
                break
    return centros


def disco(forma, cx, cy, radio):
    yy, xx = np.ogrid[:forma[0], :forma[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radio ** 2


def mapa_clases(rgb, mascara, sano, clorosis, necrotico, alfa=0.55):
    """Superposicion semitransparente de las 3 clases; fondo atenuado."""
    out = rgb.astype(np.float32)
    out[~mascara] *= 0.30
    for clase, color in [(sano, COLOR_SANO), (clorosis, COLOR_CLOROSIS),
                         (necrotico, COLOR_NECROTICO)]:
        out[clase] = (1 - alfa) * out[clase] + alfa * np.array(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def caja_de(mascara, margen, forma):
    ys, xs = np.nonzero(mascara)
    return (max(0, ys.min() - margen), min(forma[0], ys.max() + margen + 1),
            max(0, xs.min() - margen), min(forma[1], xs.max() + margen + 1))


def leyenda_clases(ax, n_s, n_c, n_n, total):
    from matplotlib.patches import Patch
    manejos = [Patch(facecolor=np.array(c) / 255, label=f"{t}: {100 * n / total:.2f} %")
               for c, t, n in [(COLOR_SANO, "Sano", n_s), (COLOR_CLOROSIS, "Clorosis", n_c),
                               (COLOR_NECROTICO, "Necrosis", n_n)]]
    # FUERA de la imagen, debajo del eje: nunca tapa la planta
    ax.legend(handles=manejos, loc="upper left", bbox_to_anchor=(0, -0.015), borderaxespad=0,
              fontsize=9, framealpha=0.9)


def recuadro_calculo(ax, lineas, fontsize):
    """
    Datos del calculo FUERA de la imagen, debajo del eje (solo presentacion).
    Si el eje tiene leyenda, el recuadro se ancla debajo de ella para no pisarla.
    """
    kw = dict(ha="left", va="top", fontsize=fontsize, color="white", family="DejaVu Sans Mono",
              linespacing=1.35, annotation_clip=False,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="black", alpha=0.85, lw=0))
    ley = ax.get_legend()
    if ley is None:
        ax.annotate("\n".join(lineas), xy=(0, -0.015), xycoords="axes fraction",
                    xytext=(4, -6), textcoords="offset points", **kw)
    else:
        ax.annotate("\n".join(lineas), xy=(0, 0), xycoords=ley,
                    xytext=(4, -10), textcoords="offset points", **kw)


def figura_planta(toma, rgb_ms, mascara, sano, clorosis, necrotico, centros, radio,
                  n_danados, n_total, sev, ruta, marco="RGB registrado al marco MS"):
    """RGB recortado a la planta + mapa de clases con las submuestras marcadas."""
    y0, y1, x0, x1 = caja_de(mascara, 60, mascara.shape)
    mapa = mapa_clases(rgb_ms, mascara, sano, clorosis, necrotico)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.8))
    axs[0].imshow(rgb_ms[y0:y1, x0:x1])
    axs[0].set_title(f"Color real ({marco})", fontsize=10, color=TINTA)
    axs[1].imshow(mapa[y0:y1, x0:x1])
    axs[1].set_title("Clases de color dentro de la mascara .npz\n"
                     "circulos: submuestras dirigidas al dano (discontinuo = azar)",
                     fontsize=10, color=TINTA)
    for k, (cx, cy, criterio, _) in enumerate(centros, 1):
        axs[1].add_patch(plt.Circle((cx - x0, cy - y0), radio, edgecolor="white",
                                    facecolor="none", linewidth=2.0,
                                    linestyle="-" if criterio == "dirigido" else "--"))
        axs[1].text(cx - x0, cy - y0 - radio - 6, f"S{k}", color="white", fontsize=10,
                    ha="center", va="bottom", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, lw=0))
    leyenda_clases(axs[1], sano.sum(), clorosis.sum(), necrotico.sum(), mascara.sum())
    recuadro_calculo(axs[1], [
        f"Píxeles Dañados:  {n_danados:,}",
        f"Píxeles Totales:  {n_total:,}",
        f"Severidad Global: {sev:.2f} %",
        f"= {n_danados:,} / {n_total:,} × 100",
        "(100 % de la máscara)",
        f"dañados = clorosis {int(clorosis.sum()):,}",
        f"        + necrosis {int(necrotico.sum()):,}",
    ], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{toma} -- Severidad Global Total {sev:.2f} %", fontsize=12, color=TINTA)
    fig.tight_layout()
    guardar_fig(fig, ruta, dpi=120, ajustar=True)


def figura_submuestra(toma, k, criterio, rgb_ms, mascara, sano, clorosis, necrotico, cx, cy, radio,
                      n_danados, n_total, n_circulo, sev, ruta):
    """Recorte de la submuestra: color real y clases, fuera del circulo atenuado."""
    forma = mascara.shape
    y0, y1 = max(0, cy - radio), min(forma[0], cy + radio + 1)
    x0, x1 = max(0, cx - radio), min(forma[1], cx + radio + 1)
    zona = disco(forma, cx, cy, radio)[y0:y1, x0:x1]
    m = mascara[y0:y1, x0:x1] & zona

    real = rgb_ms[y0:y1, x0:x1].astype(np.float32)
    real[~zona] *= 0.25
    real[zona & ~m] = real[zona & ~m] * 0.5 + np.array([60, 60, 60]) * 0.5  # no-planta
    clases = mapa_clases(rgb_ms[y0:y1, x0:x1], m, sano[y0:y1, x0:x1] & m,
                         clorosis[y0:y1, x0:x1] & m, necrotico[y0:y1, x0:x1] & m, alfa=1.0)
    clases[~zona] = (clases[~zona] * 0.35).astype(np.uint8)   # solo cuenta el circulo

    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4))
    axs[0].imshow(real.clip(0, 255).astype(np.uint8), interpolation="nearest")
    axs[0].set_title("Color real", fontsize=10, color=TINTA)
    axs[1].imshow(clases, interpolation="nearest")
    axs[1].set_title("Clases (solo planta dentro del círculo)", fontsize=10, color=TINTA)
    leyenda_clases(axs[1], (sano[y0:y1, x0:x1] & m).sum(), (clorosis[y0:y1, x0:x1] & m).sum(),
                   (necrotico[y0:y1, x0:x1] & m).sum(), max(int(m.sum()), 1))
    for ax, lineas in [
        (axs[0], [f"Píxeles Dañados: {n_danados:,}",
                  f"Píxeles Totales: {n_total:,}",
                  f"Severidad Local: {sev:.2f} %"]),
        (axs[1], [f"= {n_danados:,} / {n_total:,} × 100",
                  f"círculo {n_circulo:,} px; {n_circulo - n_total:,} fuera",
                  "de la máscara, excluidos"]),
    ]:
        recuadro_calculo(ax, lineas, fontsize=9)
    for ax in axs:
        ax.axis("off")
    ubicacion = "dirigida al daño" if criterio == "dirigido" else "al azar (sin daño restante)"
    fig.suptitle(f"{toma} -- S{k} {ubicacion}  |  centro ({cx}, {cy}), radio {radio} px\n"
                 f"Píxeles Dañados: {n_danados:,} | Píxeles Totales: {n_total:,} | "
                 f"Severidad Local: {sev:.2f} %", fontsize=10, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    guardar_fig(fig, ruta, dpi=110, ajustar=True)


def procesar_toma(planta, visita, jpg, banda_g, npz, capa, n_sub, radio, escala_radio=np.nan):
    """
    `radio` en px del marco MS. En una toma solo-RGB (banda_g None) se lleva al
    marco nativo multiplicando por `escala_radio` (escala RGB/MS de la planta).
    """
    toma = f"{planta}_{visita}"
    capas = cargar_npz(npz)
    if capa not in capas:
        raise KeyError(f"capa '{capa}' no esta en {npz.name} (hay: {sorted(capas)})")
    mascara_npz = capas[capa]

    # rgb_ms: la foto en el marco de la mascara (MS registrado en M1-M3, nativo en M4)
    rgb_ms, mascara, inliers, escala, fuera = preparar_imagen(jpg, banda_g, mascara_npz)
    nativo = banda_g is None
    if nativo and ESCALAR_RADIO_RGB_NATIVO and np.isfinite(escala_radio):
        radio = int(round(radio * escala_radio))
    marco = "RGB nativo, sin homografia" if nativo else "RGB registrado al marco MS"

    total = int(mascara.sum())
    if total == 0:
        raise RuntimeError("mascara vacia tras el registro")

    # ---- NIVEL 1: severidad global sobre el 100 % de la mascara -------------
    # Se calcula ANTES de ubicar cualquier submuestra y solo a partir de la
    # mascara completa: no es un promedio de nada.
    hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
    sano, clorosis, necrotico = clasificar_salud(hsv, mascara)
    enfermo = clorosis | necrotico
    n_s, n_c, n_n = int(sano.sum()), int(clorosis.sum()), int(necrotico.sum())
    n_danados = int(np.count_nonzero(enfermo & mascara))
    sev = severidad(n_danados, total)
    auditar_global(mascara, sano, clorosis, necrotico, n_danados, total, sev)
    firma = (n_danados, total, sev)   # para comprobar despues que el nivel 2 no la altero
    print(f"    {inliers}{'' if nativo else ' inliers'} | NIVEL 1: {n_danados:,} danados / {total:,} totales = "
          f"{sev:.2f} %  (clorosis {n_c:,} + necrosis {n_n:,})"
          + (f" | {fuera} px de mascara sin color RGB, excluidos" if fuera else ""))

    fila = OrderedDict([
        ("Toma", toma), ("Planta", planta), ("Visita", visita),
        ("Foto_RGB", jpg.name), ("Capa_Mascara_npz", capa),
        ("Inliers_Registro_RGB_MS", inliers),
        ("Marco_Coordenadas", "RGB_nativo" if nativo else "MS"),
        ("Escala_RGB_por_MS", round(escala, 4) if np.isfinite(escala) else np.nan),
        ("Pixeles_Totales_Planta", total),
        ("Pixeles_Danados_Planta", n_danados),
        ("Pixeles_Sanos_Planta", n_s),
        ("Pixeles_Clorosis_Planta", n_c),
        ("Pixeles_Necrosis_Planta", n_n),
        ("Sano_Global_pct", round(100 * n_s / total, 2)),
        ("Clorosis_Global_pct", round(100 * n_c / total, 2)),
        ("Necrosis_Global_pct", round(100 * n_n / total, 2)),
        (COL_GLOBAL, round(sev, 2)),
        ("Radio_Submuestra_px", radio),
    ])

    # ---- NIVEL 2: severidad local de cada submuestra dirigida -----------------
    carpeta_sub = CARPETA_SUBMUESTRAS / planta
    asegurar_carpeta(carpeta_sub)
    llenado = llenado_antipiso(mascara, hsv[:, :, 2], radio)
    apto = llenado >= LLENADO_MIN
    centros = elegir_submuestras_dirigidas(mascara, enfermo, n_sub, radio,
                                           semilla_toma(planta, visita), apto=apto)
    n_dir = sum(c[2] == "dirigido" for c in centros)
    fila["Submuestras_Dirigidas_al_Dano"] = n_dir
    fila["Antipiso_V_min"] = V_MIN_ANTIPISO
    fila["Antipiso_Llenado_min_pct"] = round(100 * LLENADO_MIN, 1)
    campos = ("Criterio_Ubicacion", "Centro_X_px", "Centro_Y_px", "Pixeles_Circulo_Geometrico",
              "Llenado_Antipiso_pct", "Pixeles_Totales_Local", "Pixeles_Danados_Local",
              "Clorosis_Local_pct", "Necrosis_Local_pct", "Severidad_Local_pct")
    textos = []
    for k in range(1, n_sub + 1):
        if k > len(centros):
            for campo in campos:
                fila[f"S{k}_{campo}"] = np.nan
            continue
        cx, cy, criterio, _ = centros[k - 1]
        circulo = disco(mascara.shape, cx, cy, radio)
        d = circulo & mascara                      # solo planta dentro del radio
        n_tot_k = int(np.count_nonzero(d))
        n_dan_k = int(np.count_nonzero(enfermo & d))
        n_ck, n_nk = int(np.count_nonzero(clorosis & d)), int(np.count_nonzero(necrotico & d))
        sev_k = severidad(n_dan_k, n_tot_k)
        auditar_local(mascara, enfermo, circulo, d, n_dan_k, n_tot_k, sev_k)
        AUDITORIA["submuestras"] += 1

        fila[f"S{k}_Criterio_Ubicacion"] = criterio
        fila[f"S{k}_Centro_X_px"] = cx
        fila[f"S{k}_Centro_Y_px"] = cy
        fila[f"S{k}_Pixeles_Circulo_Geometrico"] = int(np.count_nonzero(circulo))
        fila[f"S{k}_Llenado_Antipiso_pct"] = round(100 * float(llenado[cy, cx]), 2)
        if criterio != "azar_sin_filtro":
            verificar(llenado[cy, cx] >= LLENADO_MIN,
                      f"{toma} S{k}: circulo con llenado antipiso {llenado[cy, cx]:.3f} < {LLENADO_MIN}")
        fila[f"S{k}_Pixeles_Totales_Local"] = n_tot_k
        fila[f"S{k}_Pixeles_Danados_Local"] = n_dan_k
        fila[f"S{k}_Clorosis_Local_pct"] = round(100 * n_ck / n_tot_k, 2)
        fila[f"S{k}_Necrosis_Local_pct"] = round(100 * n_nk / n_tot_k, 2)
        fila[f"S{k}_Severidad_Local_pct"] = round(sev_k, 2)
        textos.append(f"S{k} {n_dan_k:,}/{n_tot_k:,}={sev_k:.1f}%"
                      + ("" if criterio == "dirigido" else " (azar)"))
        figura_submuestra(toma, k, criterio, rgb_ms, mascara, sano, clorosis, necrotico,
                          cx, cy, radio, n_dan_k, n_tot_k, int(np.count_nonzero(circulo)),
                          sev_k, carpeta_sub / f"{toma}_S{k}.png")
    print(f"    NIVEL 2 ({n_dir} dirigidas al dano): " + " | ".join(textos))

    # el nivel 2 no puede haber tocado el nivel 1
    verificar((int(np.count_nonzero(enfermo & mascara)), int(np.count_nonzero(mascara)),
               severidad(int(np.count_nonzero(enfermo & mascara)),
                         int(np.count_nonzero(mascara)))) == firma,
              "el calculo de submuestras altero la severidad global")
    AUDITORIA["tomas"] += 1

    carpeta_mapa = CARPETA_MAPAS / planta
    asegurar_carpeta(carpeta_mapa)
    figura_planta(toma, rgb_ms, mascara, sano, clorosis, necrotico, centros, radio,
                  n_danados, total, sev, carpeta_mapa / f"{toma}_mapa_severidad.png", marco)
    return fila


def auditar_barras(barras, filas, columna):
    """
    Cada barra dibujada debe medir EXACTAMENTE la severidad global de su toma,
    y esa severidad tiene que reproducirse desde los pixeles del CSV. Descarta
    que se grafique un promedio de submuestras o un valor local.
    """
    verificar(columna == COL_GLOBAL, f"la grafica usa '{columna}' en vez de {COL_GLOBAL}")
    for barra, (_, f) in zip(barras, filas.iterrows()):
        desde_px = round(100 * f["Pixeles_Danados_Planta"] / f["Pixeles_Totales_Planta"], 2)
        verificar(barra.get_height() == f[COL_GLOBAL] == desde_px,
                  f"barra de {f['Toma']} = {barra.get_height()} no es la severidad global "
                  f"({f[COL_GLOBAL]}, desde pixeles {desde_px})")
        AUDITORIA["barras"] += 1
    verificar(len(barras) == len(filas), "numero de barras distinto al de tomas")


def grafica_evolucion(df_planta, planta):
    """Barras de severidad global de UNA planta por visita (una sola serie)."""
    d = df_planta.sort_values("Visita")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(d))
    vals = d[COL_GLOBAL].to_numpy()
    barras = ax.bar(x, vals, width=0.55, color=COLOR_BARRA, zorder=2)
    auditar_barras(barras, d, COL_GLOBAL)
    # referencia visual: la severidad de la Mision 1 de esta planta (igual que el script 20)
    es_m1 = (d["Mision"] == "M1").to_numpy()
    if es_m1.any():
        ax.axhline(vals[es_m1][0], color=TINTA_SECUNDARIA, linewidth=1, linestyle="--", zorder=3)
    for xi, v, m, cambio in zip(x, vals, d["Mision"], d[COL_CAMBIO]):
        extra = "" if m == "M1" or pd.isna(cambio) else f"\n({cambio:+.2f} pts vs M1)"
        ax.text(xi, v, f"{v:.2f} %{extra}", ha="center", va="bottom", fontsize=9.5,
                color=TINTA, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}{' (ref.)' if m == 'M1' else ''}{' (solo RGB)' if mc == 'RGB_nativo' else ''}"
                        f"\n{v}" for m, v, mc in zip(d["Mision"], d["Visita"], d["Marco_Coordenadas"])],
                       fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_ylabel("Severidad global (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_ylim(0, max(vals.max() * 1.3, 1))
    ax.set_title(f"Evolucion de la severidad por color -- {planta}", fontsize=11,
                 color=TINTA, loc="left")
    ax.grid(axis="y", color=REJILLA, linewidth=0.8, zorder=0)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.tick_params(axis="y", colors=TINTA_SECUNDARIA, length=0)
    fig.text(0.01, 0.01, f"Mascara .npz: {d['Capa_Mascara_npz'].iloc[0]}  |  "
             "(clorosis + necrosis) / area de planta  |  discontinua = M1 (referencia)",
             fontsize=7.5, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / f"Evolucion_Severidad_{planta}.png", dpi=140)


def grafica_general(df):
    """Barras agrupadas: severidad global de las 8 plantas, una barra por visita."""
    plantas = sorted(df["Planta"].unique())
    visitas = sorted(df["Visita"].unique())
    # visitas = serie ORDINAL (tiempo): rampa de un solo tono, claro -> oscuro
    tonos = ["#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"][:len(visitas)]
    ancho = 0.8 / len(visitas)
    x = np.arange(len(plantas))
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, (visita, tono) in enumerate(zip(visitas, tonos)):
        # una fila por (planta, visita): se toma el valor, NO un promedio
        filas = [df[(df.Planta == p) & (df.Visita == visita)] for p in plantas]
        verificar(all(len(f) <= 1 for f in filas), "toma duplicada en la tabla")
        sub = pd.concat([f for f in filas if len(f)])
        posiciones = [x[i] + (j - (len(visitas) - 1) / 2) * ancho
                      for i, f in enumerate(filas) if len(f)]
        solo_rgb = (sub["Marco_Coordenadas"] == "RGB_nativo").all()
        barras = ax.bar(posiciones, sub[COL_GLOBAL].to_numpy(), width=ancho * 0.92,
                        color=tono, label=f"Mision {j + 1} ({visita})"
                                          + (" -- solo RGB" if solo_rgb else ""), zorder=2)
        auditar_barras(barras, sub, COL_GLOBAL)
    # referencia: severidad de la M1 de cada planta, punteada sobre su grupo de barras
    for i, p in enumerate(plantas):
        m1 = df[(df.Planta == p) & (df.Mision == "M1")]
        if len(m1):
            ax.hlines(m1[COL_GLOBAL].iloc[0], x[i] - 0.42, x[i] + 0.42, colors=TINTA_SECUNDARIA,
                      linewidth=1, linestyles="--", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(plantas, fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_ylabel("Severidad global (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_title("Severidad global por color HSV -- todas las plantas y visitas",
                 fontsize=11, color=TINTA, loc="left")
    ax.grid(axis="y", color=REJILLA, linewidth=0.8, zorder=0)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.tick_params(axis="y", colors=TINTA_SECUNDARIA, length=0)
    ax.legend(frameon=False, fontsize=9, ncol=len(visitas), loc="upper left",
              bbox_to_anchor=(0, 1.0))
    ax.set_ylim(0, df[COL_GLOBAL].max() * 1.2)
    fig.text(0.01, 0.01, f"Mascara .npz: {df['Capa_Mascara_npz'].iloc[0]}  |  "
             "(clorosis + necrosis) / area de planta  |  punteada = M1 de cada planta  |  "
             "M4 solo RGB (SAM2 nativo, sin homografia)  |  exploratorio, umbrales HSV no calibrados",
             fontsize=7.5, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / "severidad_por_planta.png", dpi=140)


def limpiar_salidas_previas():
    """
    Vacia mapas/, submuestras/, tablas/ y figuras/ de `severidad_color/`
    (archivos y subcarpetas). No toca nada fuera de esas cuatro carpetas.
    """
    print("\n=== LIMPIEZA de resultados anteriores ===")
    for carpeta in (CARPETA_MAPAS, CARPETA_SUBMUESTRAS, CARPETA_TABLAS, CARPETA_FIGURAS):
        if not carpeta.exists():
            LIMPIADOS[carpeta] = 0
            continue
        archivos = [p for p in carpeta.rglob("*") if p.is_file()]
        for p in archivos:
            p.unlink()
        for sub in sorted((p for p in carpeta.rglob("*") if p.is_dir()),
                          key=lambda p: len(p.parts), reverse=True):
            sub.rmdir()
        LIMPIADOS[carpeta] = len(archivos)
        print(f"  {carpeta.relative_to(rutas.SALIDAS)}: {len(archivos)} archivos eliminados")


def parte2_severidad(capa, n_sub, radio):
    limpiar_salidas_previas()
    print(f"\n=== PARTE 2: severidad por color HSV sobre la capa '{capa}' de los .npz ===")
    tomas = listar_tomas()
    if not tomas:
        sys.exit(f"No hay tomas con foto RGB + banda G + .npz ({rutas.DATOS}, {CARPETA_NPZ})")
    print(f"  {len(tomas)} tomas emparejadas (foto RGB <-> .npz)")
    for c in (CARPETA_SALIDA, CARPETA_TABLAS, CARPETA_MAPAS, CARPETA_SUBMUESTRAS, CARPETA_FIGURAS):
        asegurar_carpeta(c)

    # las tomas con banda MS van primero: sus homografias dan la escala RGB/MS con
    # la que se lleva el radio al marco nativo de las tomas solo-RGB (M4)
    tomas = sorted(tomas, key=lambda t: t[3] is None)
    escalas = {}                      # planta -> [escala RGB/MS de cada toma M1-M3]
    filas = []
    for i, (planta, visita, jpg, g, npz) in enumerate(tomas, 1):
        print(f"  [{i}/{len(tomas)}] {planta}_{visita}  ({jpg.name} <-> {npz.name})"
              + ("  [solo RGB: sin homografia, marco nativo]" if g is None else ""))
        escala_radio = np.nan
        if g is None:
            todas = [e for lista in escalas.values() for e in lista]
            propias = escalas.get(planta) or todas
            escala_radio = float(np.median(propias)) if propias else np.nan
            print(f"    radio {radio} px MS x escala RGB/MS {escala_radio:.3f} "
                  f"(mediana de {'sus' if escalas.get(planta) else 'todas las'} tomas M1-M3)")
        try:
            fila = procesar_toma(planta, visita, jpg, g, npz, capa, n_sub, radio, escala_radio)
            filas.append(fila)
            if g is not None:
                escalas.setdefault(planta, []).append(fila["Escala_RGB_por_MS"])
        except ErrorAuditoria:
            raise                      # un fallo de auditoria detiene todo, no se omite
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"    [ERROR] {e}; se omite la toma")

    tabla = pd.DataFrame(filas)
    if len(tabla):
        tabla = tabla.sort_values(["Planta", "Visita"]).reset_index(drop=True)
        # M1 como punto de partida (comparable con los scripts 20 y 21): las misiones
        # se numeran por fecha sobre TODAS las tomas, asi M1 es la misma fecha para
        # todas las plantas y una mision nueva se incorpora sola como M4, M5...
        orden = {v: f"M{i}" for i, v in enumerate(sorted(tabla["Visita"].unique()), 1)}
        tabla.insert(tabla.columns.get_loc("Visita") + 1, "Mision", tabla["Visita"].map(orden))
        ref_m1 = tabla[tabla["Mision"] == "M1"].set_index("Planta")[COL_GLOBAL]
        tabla.insert(tabla.columns.get_loc(COL_GLOBAL) + 1, COL_CAMBIO,
                     (tabla[COL_GLOBAL] - tabla["Planta"].map(ref_m1)).round(2))
        sin_m1 = sorted(set(tabla["Planta"]) - set(ref_m1.index))
        if sin_m1:
            print(f"  [aviso] sin Mision 1 (Cambio_vs_M1_pts = NaN): {', '.join(sin_m1)}")
    ruta_csv = CARPETA_TABLAS / "severidad_color_submuestras.csv"
    existia = ruta_csv.exists()
    tabla.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
    registrar(ruta_csv, existia)
    # las graficas se alimentan del CSV YA ESCRITO: lo que se ve es lo que se entrega
    df = pd.read_csv(ruta_csv, encoding="utf-8-sig")
    print(f"\n  Tabla maestra: {len(df)} filas")

    if len(df):
        grafica_general(df)
        for planta, d in df.groupby("Planta"):
            grafica_evolucion(d, planta)
    return df


# ==========================================================================
# REPORTE FINAL
# ==========================================================================
def reporte_final():
    """Confirmacion de limpieza + resumen de lo generado, agrupado por carpeta."""
    print("\n" + "=" * 72)
    print("REPORTE FINAL")
    print("=" * 72)

    if AUDITORIA["tomas"]:
        print(f"\n[OK] AUDITORIA MATEMATICA EXITOSA: {AUDITORIA['chequeos']:,} verificaciones, "
              "0 fallos")
        print(f"  - Nivel 1: {AUDITORIA['tomas']} tomas -- severidad global = danados / "
              "totales x 100 sobre el 100 % de la mascara (clases disjuntas, union = mascara)")
        print(f"  - Nivel 2: {AUDITORIA['submuestras']} submuestras -- solo pixeles de planta "
              "dentro de su propio radio; el nivel 1 no fue alterado")
        print(f"  - Graficas: {AUDITORIA['barras']} barras verificadas == {COL_GLOBAL} "
              "(no promedios de submuestras ni valores locales)")
        print("[OK] Las imagenes de mapas y submuestras incluyen impresos los pixeles danados, "
              "los pixeles totales y la severidad")

    if LIMPIADOS:
        total = sum(LIMPIADOS.values())
        print(f"\n[OK] Limpieza previa completada: {total} archivos viejos eliminados")
        for carpeta, n in LIMPIADOS.items():
            print(f"  - {carpeta.relative_to(rutas.SALIDAS)}/  ({n} eliminados)")
    else:
        print("\n(sin limpieza: no se corrio la Parte 2)")

    def rel(p):
        return p.relative_to(rutas.SALIDAS)

    # agrupa por carpeta de primer nivel dentro de severidad_color / segmentacion_visual
    grupos = OrderedDict()
    for ruta, estado in ESCRITOS.items():
        partes = rel(ruta).parts
        clave = Path(*partes[:2]) if partes[0] == "severidad_color" else Path(partes[0])
        grupos.setdefault(clave, []).append((ruta, estado))

    n_c = sum(e == "creado" for e in ESCRITOS.values())
    print(f"\nArchivos generados: {len(ESCRITOS)} ({n_c} nuevos, "
          f"{len(ESCRITOS) - n_c} sobrescritos)  -- raiz: {rutas.SALIDAS}")
    for clave, archivos in grupos.items():
        subcarpetas = sorted({r.parent for r, _ in archivos})
        print(f"\n  * {clave}/  -- {len(archivos)} archivos"
              + (f" en {len(subcarpetas)} subcarpetas" if len(subcarpetas) > 1 else ""))
        if len(archivos) <= 10:
            for r, estado in archivos:
                print(f"      - {r.name}  [{estado}]")
        else:
            for sub in subcarpetas:
                nombres = [r.name for r, _ in archivos if r.parent == sub]
                print(f"      - {rel(sub)}/  ({len(nombres)}: {nombres[0]} ... {nombres[-1]})")


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Severidad por color HSV usando estrictamente las mascaras .npz del framework.")
    ap.add_argument("--capa", default=CAPA_DEFAULT,
                    help=f"capa del .npz que define la planta (default {CAPA_DEFAULT}; "
                         "otras: prod_sam2, exg, sam2, prod_espectral...)")
    ap.add_argument("--solo-visual", action="store_true", help="solo Parte 1 (npz -> png/tif)")
    ap.add_argument("--solo-severidad", action="store_true", help="solo Parte 2 (severidad)")
    ap.add_argument("--n-submuestras", type=int, default=N_SUBMUESTRAS_DEFAULT)
    ap.add_argument("--radio", type=int, default=RADIO_SUBMUESTRA_PX_DEFAULT,
                    help="radio de cada submuestra circular, en px del marco MS")
    args = ap.parse_args()

    if not args.solo_severidad:
        parte1_visualizar_npz()
    if not args.solo_visual:
        parte2_severidad(args.capa, args.n_submuestras, args.radio)
    reporte_final()


if __name__ == "__main__":
    main()
