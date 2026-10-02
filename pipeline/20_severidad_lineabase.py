"""
20_severidad_lineabase.py
=========================
Script INDEPENDIENTE y exploratorio: severidad foliar por color con una LINEA
BASE INDIVIDUAL POR PLANTA, tomada de la Mision 1 de esa misma planta, y
comparando sus Misiones 1, 2, 3 y 4 contra esa referencia propia.

MISION 4 (solo RGB): no tiene bandas MS, asi que se omite la homografia. La
foto nativa (5280x3956) se enmascara con el `prod_sam2` que genera el script 22
en ese mismo marco, se convierte a CIELAB y cada pixel se asigna al centroide
mas cercano (Delta E) de la linea base M1 de su planta. Los centroides se
midieron sobre el RGB re-muestreado al marco MS, pero CIELAB es un espacio de
color absoluto: la comparacion no depende de la resolucion. Las submuestras
de M4 usan las coordenadas y el radio del CSV del 19, que para M4 ya estan en
px nativos. `Inliers_Registro_RGB_MS` = "RGB Nativo" marca esas filas.

NO modifica ningun script numerado. Del script 19 IMPORTA (solo lectura, su
main() no se ejecuta) los umbrales HSV, `clasificar_salud` y los colores
teoricos, y LEE su CSV de submuestras (coordenadas); las funciones de
mascara/geometria estan COPIADAS literalmente del 19. Todo lo que escribe
queda dentro de `salidas/severidad_lineabase_m1/`.

--------------------------------------------------------------------------
LINEA BASE: GUIADA POR HSV E INDIVIDUAL POR PLANTA
--------------------------------------------------------------------------
Para cada planta se toma SOLO su toma de la Mision 1 y, sobre TODOS sus
pixeles de mascara (sin submuestrear):
  1. `clasificar_salud()` del script 19 (umbrales HSV exactos) los separa en
     sano / clorosis / necrotico (residuo);
  2. el centroide de cada rol es el color PROMEDIO en CIELAB de su grupo;
  3. si un grupo queda vacio, se usa el color teorico del 19 (COLOR_SANO /
     COLOR_CLOROSIS / COLOR_NECROTICO) y se marca como RESPALDO.
Los 3 centroides se guardan en `baselines[planta]`.

HSV solo se usa para ENTRENAR (partir la M1). La clasificacion de las 3
misiones es en CIELAB: cada pixel va al centroide mas cercano DE SU PLANTA
(Delta E 1976). Si queda mas cerca del amarillo o del cafe de su M1 que del
verde, es dano.

--------------------------------------------------------------------------
LIMITACIONES -- leer antes de citar un numero
--------------------------------------------------------------------------
  1. LA LINEA BASE HEREDA LOS UMBRALES DEL 19. En M1 el follaje es ~92 %
     verde (script 16): los grupos clorosis/necrosis de cada planta son
     chicos, y la necrosis del 19 es el residuo, que incluye la sombra
     propia (V < 40) y, con `prod_sam2`, algo de fondo. El script
     DIAGNOSTICA el tono real de cada centroide por angulo de tono CIELAB
     (h_ab) y croma (C*) y lo avisa. Asignar al centroide mas cercano NO
     reproduce los cortes HSV del 19: la frontera queda a mitad de camino
     entre los promedios. La severidad de la M1 no es cero: es el nivel de
     referencia de esa planta, y lo interpretable es el CAMBIO
     (`N1_Cambio_vs_M1_pts`).
  2. LINEAS BASE DISTINTAS -> SEVERIDADES NO COMPARABLES ENTRE PLANTAS. Cada
     mascara se mide con su propia regla; comparar la severidad de mascara_01
     con la de mascara_06 compara dos reglas distintas. Comparar cada mascara
     consigo misma en el tiempo si es valido.
  3. CAPA `prod_sam2`: silueta completa, pero mete ~2 % de fondo (maceta,
     tierra, lona; CLAUDE.md 13a ronda), que por oscuro tiende a caer en la
     cola "cafe". `--capa prod_exg` da ~0 % de fondo.
  4. Entre misiones cambia la iluminacion (difusa en M1, mas directa en M2-M3,
     ver CLAUDE.md); un cambio de color de la foto RGB puede ser luz, no
     planta. La linea base de M1 no corrige eso.
  5. Las submuestras vienen del 19, que las DIRIGIO al dano segun SU propia
     clasificacion y SU capa de mascara (su ultima corrida: `prod_exg`).
     Estan sesgadas hacia arriba; no promediarlas como estimador de la planta.
  6. No reemplaza a GNDVI ni entra a ninguna conclusion del estudio.

--------------------------------------------------------------------------
CALCULO EN DOS NIVELES
--------------------------------------------------------------------------
  Nivel 1 -- Severidad Global = (clorosis + necrosis) en TODA la mascara /
    pixeles de TODA la mascara x 100.
  Nivel 2 -- 4 submuestras circulares (S1-S4) ANCLADAS al script 19: centro
    (X, Y) y radio se leen de `severidad_color/tablas/
    severidad_color_submuestras.csv`, toma por toma; aqui no se calcula
    ninguna posicion. Severidad local = danados / pixeles de PLANTA dentro
    del circulo x 100. Sin coordenadas validas: aviso y solo nivel 1.
  Cada numero se recalcula desde las matrices booleanas (auditoria); cualquier
  discrepancia detiene el script con ErrorAuditoria.

--------------------------------------------------------------------------
ARQUITECTURA DE SALIDA (2026-09-28)
--------------------------------------------------------------------------
  * N CONSTANTE POR GRUPO (2026-10-01): toda mascara evaluada de un mismo grupo
    tiene EXACTAMENTE el mismo numero de pixeles validos, N = la mascara mas
    chica DE ESE GRUPO (`n_objetivo_por_grupo()`; o `--n-pixeles`, comun a los
    dos). Antes era la mas chica de toda la corrida y las Nacional bajaban al N
    de una CCN51. Se logra por RAREFACCION (submuestreo uniforme sin
    reemplazo, ver `rarefaccionar()`), aplicada al preparar cada toma y ANTES
    de la linea base y de las severidades. La severidad sigue siendo la misma
    proporcion; lo que se iguala es el tamano de muestra (y con el, los
    conteos absolutos y la varianza de cada estimacion).
  * GRUPOS: mascara_01-05 = "Nacional", mascara_06-08 = "CCN51". Cada salida
    (carpetas, CSV, graficas generales, lineas base) va separada por grupo.
  * NOMENCLATURA: las carpetas de datos se siguen llamando `planta_XX`; todo lo
    que el script produce dice `mascara_XX`. Solo la busqueda en el CSV del 19
    (que es entrada) vuelve al nombre `planta_XX`.
  * La tabla combinada se llama `comparativo_severidad_lineabase_mascaras.csv`.
  * CUARTEO aislado (2026-10-01): `tablas/<grupo>/evolucion_cuarteo_<grupo>.csv`
    (metadata + columnas de cuarteo) y `figuras/<grupo>/cuarteo/
    Evolucion_Cuarteo_mascara_XX.png` (Q1-Q4 por mision + promedio punteado).

Uso (desde `pipeline/`):
    python 20_severidad_lineabase.py
    python 20_severidad_lineabase.py --capa prod_exg
    python 20_severidad_lineabase.py --n-pixeles 350000
"""
import argparse
import glob
import hashlib
import importlib.util
import sys
import zlib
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
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import Patch

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas  # solo para LEER donde estan las carpetas


def _importar(ruta, nombre):
    """Carga un script numerado como modulo (solo lectura: su main() no se ejecuta)."""
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Umbrales HSV, `clasificar_salud` y colores teoricos EXACTOS del script 19:
# se importan (no se copian), asi no pueden desincronizarse
S19 = _importar(BASE / "19_severidad_color_submuestras.py", "s19")

# --------------------------------------------------------------------------
# CONFIGURACION
# --------------------------------------------------------------------------
CARPETA_NPZ = rutas.SALIDAS / "segmentacion" / "mascaras"     # entrada, solo lectura
CARPETA_SALIDA = rutas.SALIDAS / "severidad_lineabase_m1"
CARPETA_MAPAS = CARPETA_SALIDA / "mapas"
CARPETA_SUBMUESTRAS = CARPETA_SALIDA / "submuestras"
CARPETA_CUARTEO = CARPETA_SALIDA / "submuestras_cuarteo"
CARPETA_TABLAS = CARPETA_SALIDA / "tablas"
CARPETA_FIGURAS = CARPETA_SALIDA / "figuras"

CAPA_DEFAULT = "prod_sam2"         # silueta completa (SAM2 rellena huecos entre hojas)
CSV_SCRIPT_19 = rutas.SALIDAS / "severidad_color" / "tablas" / "severidad_color_submuestras.csv"
N_SUBMUESTRAS_DEFAULT = 4

ROLES = ("sano", "clorosis", "necrosis")
NOMBRE_ROL = {"sano": "Verde (Sano)", "clorosis": "Amarillo (Clorosis)",
              "necrosis": "Cafe/Oscuro (Necrosis)"}
CORTO_ROL = {"sano": "Verde", "clorosis": "Amarillo", "necrosis": "Cafe"}
# colores de DIBUJO de las clases (fijos y contrastados; los centroides reales
# de cada planta se imprimen en hexadecimal sobre cada imagen)
COLOR_CLASE = {"sano": (40, 160, 40), "clorosis": (235, 205, 40), "necrosis": (135, 72, 30)}

TONOS_MISION = ["#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"]   # rampa ordinal (tiempo)
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
REJILLA = "#e4e3df"

COL_GLOBAL = "N1_Severidad_Global_pct"   # la UNICA columna que grafican las figuras
CRITERIO_CLONADO = "Clonado_Script_19"
REGISTRO_RGB_NATIVO = S19.REGISTRO_RGB_NATIVO   # "RGB Nativo": toma sin homografia (M4)

# grupos biologicos por numero de mascara (diseno experimental, CLAUDE.md)
GRUPOS = OrderedDict([("Nacional", range(1, 6)), ("CCN51", range(6, 9))])
SEMILLA_RAREFACCION = 20260928      # + crc32 de la toma: reproducible y distinta por toma

ESCRITOS = OrderedDict()
LIMPIADOS = OrderedDict()
AUDITORIA = {"chequeos": 0, "tomas": 0, "submuestras": 0, "cuarteos": 0, "barras": 0, "lineas_base": 0,
             "rarefacciones": 0}


# ==========================================================================
# NOMENCLATURA Y GRUPOS
# ==========================================================================
def id_mascara(planta):
    """'planta_03' (carpeta de datos) -> 'mascara_03' (todo lo que se produce)."""
    if not planta.startswith("planta_"):
        raise ValueError(f"carpeta de datos inesperada: {planta}")
    return "mascara_" + planta[len("planta_"):]


def toma_datos(toma):
    """'mascara_03_2026-07-06' -> 'planta_03_2026-07-06': solo para buscar en el CSV del 19."""
    return "planta_" + toma[len("mascara_"):]


def grupo_de(mascara_id):
    n = int(mascara_id.split("_")[1])
    for grupo, numeros in GRUPOS.items():
        if n in numeros:
            return grupo
    raise ValueError(f"{mascara_id}: numero fuera de los grupos {dict(GRUPOS)}")


def numero_mascara(mascara_id):
    return int(mascara_id.split("_")[1])


def clave_taxonomica(mascara_id):
    """Orden de presentacion ESTRICTO: primero Nacional, luego CCN51; dentro, 01 -> 08."""
    return list(GRUPOS).index(grupo_de(mascara_id)), numero_mascara(mascara_id)


def ordenar_taxonomico(df, extra=()):
    """
    Filas en orden Nacional -> CCN51 y mascara_01 -> mascara_08 (`Grupo` como
    pd.Categorical con el orden de GRUPOS), y despues por las columnas `extra`
    (Visita / Mision). Solo reordena filas: no toca ningun valor.
    """
    d = df.copy()
    d["Grupo"] = pd.Categorical(d["Grupo"], categories=list(GRUPOS), ordered=True)
    verificar(not d["Grupo"].isna().any(), "grupo fuera de GRUPOS al ordenar")
    d["_n"] = d["Mascara"].map(numero_mascara)
    d = d.sort_values(["Grupo", "_n", *extra], kind="stable").drop(columns="_n")
    d["Grupo"] = d["Grupo"].astype(str)
    return d.reset_index(drop=True)


# ==========================================================================
# ESCALAMIENTO DE MASCARAS A N PIXELES CONSTANTE -- RAREFACCION
# ==========================================================================
def rarefaccionar(mascara, n_objetivo, toma):
    """
    Sub-mascara con EXACTAMENTE `n_objetivo` pixeles, elegidos al azar, SIN
    reemplazo y con la misma probabilidad (N / A) entre los A pixeles de
    `mascara`. Semilla fija por toma: la corrida es reproducible.

    POR QUE RAREFACCION Y NO REDIMENSIONAR LA IMAGEN:
      - Redimensionar (bilineal/bicubico) inventa pixeles mezcla en cada borde
        de hoja y de lesion: colores / GNDVI que no son ni hoja ni fondo ni
        dano, y que cambian de clase. Vecino mas cercano no los inventa, pero
        duplica o descarta pixeles de forma no uniforme (aliasing).
      - Un reescalado nunca da un area EXACTA: habria que completar erosionando
        o dilatando el borde, o sea cambiar la forma de la hoja.
      - Moveria el marco de coordenadas y los circulos S1-S4 del script 19
        dejarian de caer en el mismo tejido.
    La rarefaccion (el estandar en ecologia para comparar muestras a igual
    esfuerzo de muestreo) no crea, modifica ni desplaza ningun pixel: solo
    decide cuales cuentan. Como cada pixel entra con la misma probabilidad,
    cada hoja y cada lesion aporta en proporcion a su area (la topologia se
    conserva en esperanza), la severidad es un estimador INSESGADO de la de la
    mascara completa, y su error (hipergeometrico) es < 0.08 pts con N ~4e5.
    Tambien iguala tomas de resolucion distinta (M4 va en el marco RGB nativo,
    ~2.6x mas pixeles por la misma hoja que el marco MS).
    """
    idx = np.flatnonzero(mascara)
    if n_objetivo > idx.size:
        raise ValueError(f"{toma}: se piden {n_objetivo:,} px y la mascara tiene {idx.size:,}; "
                         "no se inventan pixeles")
    rng = np.random.default_rng(SEMILLA_RAREFACCION + zlib.crc32(toma.encode()))
    elegidos = rng.choice(idx, size=n_objetivo, replace=False)
    out = np.zeros(mascara.size, bool)
    out[elegidos] = True
    out = out.reshape(mascara.shape)
    verificar(int(np.count_nonzero(out)) == n_objetivo and not (out & ~mascara).any(),
              f"{toma}: la rarefaccion no dio {n_objetivo} px dentro de la mascara")
    AUDITORIA["rarefacciones"] += 1
    return out


def n_objetivo_por_grupo(completos, grupo_toma, n_manual=None):
    """
    N de rarefaccion INDEPENDIENTE por grupo biologico (2026-10-01): la mascara mas
    chica de CADA grupo, no la de toda la corrida. Antes las Nacional bajaban al N
    de la CCN51 mas chica; ahora cada grupo conserva todos los pixeles que su propia
    mascara minima permite. Las severidades son comparables DENTRO de un grupo (mismo
    N); entre grupos ya lo eran como proporcion, solo cambia el tamano de muestra.
    `n_manual` (--n-pixeles) se aplica a los dos grupos y debe caber en ambos.
    """
    n_grupo = OrderedDict()
    for grupo in GRUPOS:
        tomas_g = [t for t in completos if grupo_toma[t] == grupo]
        if not tomas_g:
            continue
        t_min = min(tomas_g, key=completos.get)
        t_max = max(tomas_g, key=completos.get)
        n = n_manual or completos[t_min]
        if n > completos[t_min]:
            sys.exit(f"--n-pixeles {n:,} supera la mascara mas chica del grupo {grupo} "
                     f"({t_min}: {completos[t_min]:,} px); la rarefaccion no inventa pixeles")
        n_grupo[grupo] = n
        print(f"  n_objetivo_{grupo} = {n:,} px  | mas chica del grupo: {t_min} "
              f"({completos[t_min]:,} px) | mas grande: {t_max} ({completos[t_max]:,} px)")
    return n_grupo


# ==========================================================================
# E/S
# ==========================================================================
def guardar_fig(fig, ruta, dpi, ajustar=False):
    """ajustar=True: el lienzo crece para incluir leyenda y recuadros colocados FUERA de los ejes."""
    fig.savefig(ruta, dpi=dpi, facecolor="white",
                **({"bbox_inches": "tight", "pad_inches": 0.2} if ajustar else {}))
    plt.close(fig)
    ESCRITOS[Path(ruta)] = True


def guardar_csv(df, ruta):
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    ESCRITOS[Path(ruta)] = True


def limpiar_salidas_previas():
    """Vacia mapas/, submuestras/, submuestras_cuarteo/, tablas/ y figuras/ de severidad_lineabase_m1/."""
    print("\n=== LIMPIEZA de resultados anteriores ===")
    for carpeta in (CARPETA_MAPAS, CARPETA_SUBMUESTRAS, CARPETA_CUARTEO, CARPETA_TABLAS,
                    CARPETA_FIGURAS):
        n = 0
        bloqueados = []
        if carpeta.exists():
            for p in [p for p in carpeta.rglob("*") if p.is_file()]:
                try:
                    p.unlink()
                    n += 1
                except PermissionError:      # abierto en un visor (unidad de red): se avisa
                    bloqueados.append(p.name)
            for sub in sorted((p for p in carpeta.rglob("*") if p.is_dir()),
                              key=lambda p: len(p.parts), reverse=True):
                if not any(sub.iterdir()):
                    sub.rmdir()
        carpeta.mkdir(parents=True, exist_ok=True)
        LIMPIADOS[carpeta] = n
        print(f"  {carpeta.relative_to(rutas.SALIDAS)}/: {n} archivos eliminados")
        if bloqueados:
            print(f"    [AVISO] no se pudieron borrar (abiertos en otro programa): "
                  f"{', '.join(bloqueados)} -- quedan como restos VIEJOS, no son de esta corrida")


def cargar_npz(ruta):
    """{capa: matriz booleana (alto, ancho)} desempaquetando np.packbits."""
    z = np.load(ruta)
    if "forma" not in z.files:
        raise ValueError(f"{ruta.name} no tiene clave 'forma'")
    alto, ancho = (int(x) for x in z["forma"])
    n = alto * ancho
    return {k: np.unpackbits(z[k])[:n].astype(bool).reshape(alto, ancho)
            for k in z.files if k != "forma"}


def listar_tomas():
    """[(planta, visita, jpg, banda_g, npz)] emparejando foto RGB con su .npz."""
    tomas = []
    for carpeta_planta in sorted(rutas.DATOS.glob("planta_*")):
        for carpeta_visita in sorted(carpeta_planta.glob("visita_*")):
            planta = carpeta_planta.name
            visita = carpeta_visita.name.replace("visita_", "")
            jpgs = sorted(glob.glob(str(carpeta_visita / "*_D.JPG")))
            gs = sorted(glob.glob(str(carpeta_visita / "*_MS_G.TIF")))
            npz = CARPETA_NPZ / f"{planta}_{visita}_mascaras.npz"
            if not (jpgs and npz.exists()):
                print(f"  [aviso] {planta}_{visita}: falta foto RGB o .npz; se omite")
                continue
            # banda_g None = toma SOLO RGB (Mision 4): mascara en el marco RGB nativo
            tomas.append((planta, visita, Path(jpgs[0]), Path(gs[0]) if gs else None, npz))
    return tomas


# ==========================================================================
# GEOMETRIA -- registro RGB -> marco MS (copia literal del script 19)
# ==========================================================================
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


def preparar_toma(jpg, banda_g, npz, capa):
    """
    Misma secuencia que `procesar_toma` del script 19: capa del .npz tal cual,
    RGB registrado al marco MS, y se quitan los pixeles de mascara sin color.
    """
    print(f"    Cargando máscara estricta capa: {capa}  ({npz.name})")
    capas = cargar_npz(npz)
    if capa not in capas:
        raise KeyError(f"capa '{capa}' no esta en {npz.name} (hay: {sorted(capas)})")
    mascara_npz = capas[capa]

    rgb = np.array(Image.open(jpg).convert("RGB"))
    if banda_g is None:
        # Mision 4: sin bandas MS no hay homografia. La mascara (script 22) ya esta
        # en el marco nativo de la foto; se usa tal cual. CIELAB es un espacio de
        # color absoluto, asi que los centroides de la M1 (medidos sobre el RGB
        # re-muestreado al marco MS) se comparan sin importar la resolucion.
        if rgb.shape[:2] != mascara_npz.shape:
            raise ValueError(f"toma solo-RGB: mascara {mascara_npz.shape} no esta en el marco "
                             f"nativo de la foto {rgb.shape[:2]} (correr el script 22)")
        print("    [RGB NATIVO] sin banda G: se omite la homografia")
        return rgb, mascara_npz, REGISTRO_RGB_NATIVO, 0
    H, inliers = registrar_rgb_a_ms(rgb, tifffile.imread(str(banda_g)))
    rgb_ms = rgb_al_marco_ms(rgb, H, mascara_npz.shape)
    con_color = rgb_ms.sum(2) > 0
    mascara = mascara_npz & con_color          # la MISMA matriz .npz, sin pixeles sin color
    fuera = int(mascara_npz.sum() - mascara.sum())
    if not mascara.any():
        raise RuntimeError("mascara vacia tras el registro")
    return rgb_ms, mascara, inliers, fuera


# ==========================================================================
# COLOR (solo CIELAB)
# ==========================================================================
def rgb_a_lab(rgb):
    """CIELAB en float: L* [0,100], a*, b* ~[-128,127]."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def lab_a_rgb8(lab):
    px = np.asarray(lab, np.float32).reshape(1, 1, 3)
    return (np.clip(cv2.cvtColor(px, cv2.COLOR_Lab2RGB), 0, 1) * 255).round().astype(np.uint8)[0, 0]


def hex_de_lab(lab):
    return "#{:02X}{:02X}{:02X}".format(*lab_a_rgb8(lab))


def tono_lab(lab):
    """
    (h_ab en grados, croma C*, descripcion) calculados SOLO en CIELAB.
    h_ab ~40 rojo, ~70 naranja/cafe, ~90 amarillo, ~105 oliva, ~130-160 verde,
    ~250 azul.
    """
    L, a, b = (float(x) for x in lab)
    h = float(np.degrees(np.arctan2(b, a)) % 360)
    c = float(np.hypot(a, b))
    if L < 30:
        desc = "oscuro"
    elif c < 10:
        desc = "gris/desaturado"
    elif 100 <= h < 115:
        desc = "oliva (amarillo-verdoso)"
    elif 115 <= h < 200:
        desc = "verde"
    elif 75 <= h < 100:
        desc = "amarillo"
    elif 20 <= h < 75:
        desc = "cafe/naranja"
    else:
        desc = "azul/otro"
    return h, c, desc


def extraer_linea_base_planta(planta, rgb_ms, mascara):
    """
    ENTRENAMIENTO GUIADO POR HSV, INDIVIDUAL POR PLANTA.

    Sobre TODOS los pixeles de mascara (mascara == True) de la Mision 1 de
    ESTA planta se aplica `clasificar_salud()` del script 19, con sus umbrales
    exactos: eso separa la planta en sano / clorosis / necrotico. El centroide
    de cada rol es el color PROMEDIO en CIELAB de su grupo. Si un grupo queda
    vacio se usa el color teorico del 19 (COLOR_SANO / COLOR_CLOROSIS /
    COLOR_NECROTICO) como respaldo.
    Devuelve (centroides LAB (3, 3) en el orden [sano, clorosis, necrosis],
    OrderedDict con la fila de la tabla de lineas base).
    """
    rgb_planta = rgb_ms[mascara]
    verificar(len(rgb_planta) == int(np.count_nonzero(mascara)),
              f"{planta}: el pool de la linea base no coincide con la mascara")
    verificar(bool((rgb_planta.sum(1) > 0).all()),
              f"{planta}: pixeles negros/vacios (sin color RGB) en la linea base")
    hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
    grupos = dict(zip(ROLES, S19.clasificar_salud(hsv, mascara)))
    verificar(np.array_equal(grupos["sano"] | grupos["clorosis"] | grupos["necrosis"], mascara),
              f"{planta}: los grupos HSV del 19 no cubren exactamente la mascara")
    lab = rgb_a_lab(rgb_ms)
    respaldo = {"sano": S19.COLOR_SANO, "clorosis": S19.COLOR_CLOROSIS,
                "necrosis": S19.COLOR_NECROTICO}

    centroides, origen = [], {}
    for r in ROLES:
        if grupos[r].any():
            centroides.append(lab[grupos[r]].astype(np.float64).mean(0))
            origen[r] = "promedio_M1_de_esta_planta"
        else:
            centroides.append(rgb_a_lab(np.array(respaldo[r], np.uint8).reshape(1, 1, 3))
                              .reshape(3).astype(np.float64))
            origen[r] = "RESPALDO_teorico_script_19"
    centroides = np.array(centroides, np.float32)
    AUDITORIA["lineas_base"] += 1

    total = int(mascara.sum())
    fila = OrderedDict([("Planta", planta), ("Pixeles_M1", total)])
    for r, c in zip(ROLES, centroides):
        h, croma, desc = tono_lab(c)
        pre = CORTO_ROL[r]
        n_r = int(grupos[r].sum())
        fila[f"{pre}_Hex"] = hex_de_lab(c)
        fila[f"{pre}_Origen"] = origen[r]
        fila[f"{pre}_Pixeles_Grupo_HSV_M1"] = n_r
        fila[f"{pre}_Grupo_HSV_M1_pct"] = round(100 * n_r / total, 2)
        fila[f"{pre}_L"] = round(float(c[0]), 3)
        fila[f"{pre}_a"] = round(float(c[1]), 3)
        fila[f"{pre}_b"] = round(float(c[2]), 3)
        fila[f"{pre}_h_ab_grados"] = round(h, 1)
        fila[f"{pre}_Croma"] = round(croma, 2)
        fila[f"{pre}_Tono_Real_LAB"] = desc
    return centroides, fila


def clasificar(rgb_ms, mascara, centroides):
    """
    Asigna cada pixel de la mascara al centroide mas cercano (Delta E 1976)
    de la linea base de SU planta. Devuelve (clases, distancia al verde, lab).
    """
    lab = rgb_a_lab(rgb_ms)[mascara]
    d = np.linalg.norm(lab[:, None, :] - centroides[None, :, :], axis=2)
    etiqueta = np.argmin(d, axis=1)
    clases = {}
    for j, rol in enumerate(ROLES):
        m = np.zeros(mascara.shape, bool)
        m[mascara] = etiqueta == j
        clases[rol] = m
    return clases, d[:, 0], lab


# ==========================================================================
# AUDITORIA
# ==========================================================================
class ErrorAuditoria(RuntimeError):
    pass


def verificar(condicion, mensaje):
    AUDITORIA["chequeos"] += 1
    if not condicion:
        raise ErrorAuditoria(mensaje)


def severidad(n_danados, n_total):
    return float("nan") if n_total == 0 else 100.0 * n_danados / n_total


def firma(centroides):
    return hashlib.sha256(np.ascontiguousarray(centroides).tobytes()).hexdigest()


def auditar_global(mascara_id, mascara, clases, lab, centroides, firmas, n_danados, n_total, sev):
    s, c, n = clases["sano"], clases["clorosis"], clases["necrosis"]
    verificar(firma(centroides) == firmas[mascara_id],
              f"los centroides usados no son la linea base de {mascara_id}")
    otras = [p for p, f in firmas.items() if p != mascara_id and f == firmas[mascara_id]]
    verificar(not otras, f"la linea base de {mascara_id} coincide con la de {otras}")
    verificar(not (s & c).any() and not (s & n).any() and not (c & n).any(),
              "clases superpuestas")
    verificar(np.array_equal(s | c | n, mascara), "la union de las clases no es la mascara")
    d2 = ((lab[:, None, :] - centroides[None, :, :]) ** 2).sum(2)   # otra via al vecino
    verificar(np.array_equal(np.argmin(d2, axis=1), np.select([s[mascara], c[mascara]], [0, 1], 2)),
              "un pixel no quedo en su centroide mas cercano")
    verificar(n_total == int(np.count_nonzero(mascara)), "total != mascara completa")
    verificar(n_danados == int(np.count_nonzero((c | n) & mascara)), "danados inconsistentes")
    verificar(sev == 100.0 * np.count_nonzero(c | n) / np.count_nonzero(mascara),
              "severidad global no reproducible")


def auditar_local(mascara, enfermo, circulo, d, n_danados, n_total, sev_k):
    verificar(not (d & ~mascara).any() and not (d & ~circulo).any(),
              "la submuestra incluye pixeles fuera del circulo o de la mascara")
    verificar(n_total == int(np.count_nonzero(mascara & circulo)), "total local inconsistente")
    verificar(n_danados == int(np.count_nonzero(enfermo & mascara & circulo)),
              "danados locales inconsistentes")
    verificar(sev_k == 100.0 * n_danados / n_total, "severidad local no reproducible")


def auditar_barras(barras, filas):
    for barra, (_, f) in zip(barras, filas.iterrows()):
        desde_px = round(100 * f["N1_Pixeles_Danados"] / f["N1_Pixeles_Totales"], 2)
        verificar(barra.get_height() == f[COL_GLOBAL] == desde_px,
                  f"barra de {f['Toma']} = {barra.get_height()} no es la severidad global")
        AUDITORIA["barras"] += 1
    verificar(len(barras) == len(filas), "numero de barras distinto al de tomas")


# ==========================================================================
# SUBMUESTRAS ANCLADAS AL SCRIPT 19 (no se calcula ninguna posicion aqui)
# ==========================================================================
def disco(forma, cx, cy, radio):
    yy, xx = np.ogrid[:forma[0], :forma[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radio ** 2


def cargar_coordenadas_19(n_sub):
    """
    {toma: (centros, radio, capa_19)} leido del CSV del script 19, donde
    centros = [(cx, cy, "Clonado_Script_19"), ...] para S1..S<n_sub>, o None
    si alguna coordenada de esa toma falta o es NaN. Tambien se clona el
    radio, para que los circulos sean EXACTAMENTE las mismas regiones.
    Las coordenadas estan en el marco de la mascara de esa toma: MS
    (2592x1944) en M1-M3, RGB nativo (5280x3956) en M4. Es el mismo marco del
    .npz, asi que valen aunque el 19 se haya corrido con otra capa.
    """
    if not CSV_SCRIPT_19.exists():
        sys.exit(f"No existe {CSV_SCRIPT_19}: correr primero el script 19 "
                 "(el nivel 2 del 20 usa sus coordenadas)")
    # lectura FRESCA del disco en cada corrida: sin cache ni copia en memoria
    print(f"Leyendo coordenadas frescas de submuestras desde: {CSV_SCRIPT_19.resolve()}")
    from datetime import datetime
    print(f"  (CSV modificado: {datetime.fromtimestamp(CSV_SCRIPT_19.stat().st_mtime):%Y-%m-%d %H:%M:%S})")
    d19 = pd.read_csv(CSV_SCRIPT_19, encoding="utf-8-sig")
    columnas = [f"S{k}_Centro_{e}_px" for k in range(1, n_sub + 1) for e in "XY"]
    faltan = [c for c in columnas + ["Radio_Submuestra_px"] if c not in d19.columns]
    if faltan:
        sys.exit(f"El CSV del 19 no tiene las columnas {faltan}")
    coords = {}
    for _, f in d19.iterrows():
        radio = None if pd.isna(f["Radio_Submuestra_px"]) else int(f["Radio_Submuestra_px"])
        if f[columnas].isna().any() or radio is None:
            centros = None
        else:
            centros = [(int(f[f"S{k}_Centro_X_px"]), int(f[f"S{k}_Centro_Y_px"]),
                        CRITERIO_CLONADO) for k in range(1, n_sub + 1)]
        coords[f["Toma"]] = (centros, radio, f["Capa_Mascara_npz"])
    return coords


# ==========================================================================
# FIGURAS POR TOMA
# ==========================================================================
def mapa_clases(rgb, mascara, clases, alfa=0.55):
    out = rgb.astype(np.float32)
    out[~mascara] *= 0.30
    for rol in ROLES:
        m = clases[rol]
        out[m] = (1 - alfa) * out[m] + alfa * np.array(COLOR_CLASE[rol], np.float32)
    return out.clip(0, 255).astype(np.uint8)


def texto_linea_base(lb):
    return (f"Línea Base M1 (Esta Máscara): Verde [{lb['Verde_Hex']}] | "
            f"Amarillo [{lb['Amarillo_Hex']}] | Café [{lb['Cafe_Hex']}]")


def texto_calculo(n_dan, n_tot, sev):
    return f"Píxeles Dañados: {n_dan:,} | Totales: {n_tot:,} | Severidad: {sev:.2f}%"


def recuadro(ax, lineas, fontsize):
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


def leyenda(ax, clases, total, lb):
    manejos = [Patch(facecolor=np.array(COLOR_CLASE[r]) / 255,
                     label=f"{NOMBRE_ROL[r]} [base {lb[CORTO_ROL[r] + '_Hex']}]: "
                           f"{100 * clases[r].sum() / max(total, 1):.2f} %")
               for r in ROLES]
    # FUERA de la imagen, debajo del eje: nunca tapa la planta
    ax.legend(handles=manejos, loc="upper left", bbox_to_anchor=(0, -0.015), borderaxespad=0,
              fontsize=8, framealpha=0.9)


def figura_mascara(toma, mision, grupo, rgb_ms, mascara, clases, centros, radio, n_dan, n_tot,
                   sev, n_completa, lb, ruta, marco="RGB registrado al marco MS"):
    ys, xs = np.nonzero(mascara)
    y0, y1 = max(0, ys.min() - 60), min(mascara.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(mascara.shape[1], xs.max() + 61)
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.2))
    axs[0].imshow(rgb_ms[y0:y1, x0:x1])
    axs[0].set_title(f"Color real ({marco})", fontsize=10, color=TINTA)
    axs[1].imshow(mapa_clases(rgb_ms, mascara, clases)[y0:y1, x0:x1], interpolation="nearest")
    axs[1].set_title("Clase = centroide más cercano de la línea base M1 DE ESTA MÁSCARA\n"
                     f"{n_tot:,} px evaluados = rarefacción uniforme de {n_completa:,} "
                     f"({100 * n_tot / n_completa:.1f} %)\n"
                     "círculos: submuestras en las coordenadas del script 19",
                     fontsize=10, color=TINTA)
    for k, (cx, cy, _) in enumerate(centros, 1):
        axs[1].add_patch(plt.Circle((cx - x0, cy - y0), radio, edgecolor="white",
                                    facecolor="none", linewidth=2.0))
        axs[1].text(cx - x0, cy - y0 - radio - 6, f"S{k}", color="white", fontsize=10,
                    ha="center", va="bottom", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, lw=0))
    leyenda(axs[1], clases, n_tot, lb)
    recuadro(axs[1], ["Línea Base M1 (Esta Máscara):",
                      f"  Verde [{lb['Verde_Hex']}] | Amarillo [{lb['Amarillo_Hex']}]",
                      f"  Café [{lb['Cafe_Hex']}]",
                      f"Píxeles Dañados: {n_dan:,}", f"Totales: {n_tot:,}",
                      f"Severidad: {sev:.2f} %",
                      f"= {n_dan:,} / {n_tot:,} × 100",
                      f"dañados = clorosis {int(clases['clorosis'].sum()):,}",
                      f"        + necrosis {int(clases['necrosis'].sum()):,}"], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{toma} ({mision}) -- grupo {grupo}\n{texto_linea_base(lb)}\n"
                 f"{texto_calculo(n_dan, n_tot, sev)}",
                 fontsize=10.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    guardar_fig(fig, ruta, dpi=120, ajustar=True)


def figura_submuestra(toma, k, criterio, rgb_ms, mascara, clases, cx, cy, radio,
                      n_dan, n_tot, n_circ, sev, lb, ruta):
    forma = mascara.shape
    y0, y1 = max(0, cy - radio), min(forma[0], cy + radio + 1)
    x0, x1 = max(0, cx - radio), min(forma[1], cx + radio + 1)
    zona = disco(forma, cx, cy, radio)[y0:y1, x0:x1]
    m = mascara[y0:y1, x0:x1] & zona
    real = rgb_ms[y0:y1, x0:x1].astype(np.float32)
    real[~zona] *= 0.25
    real[zona & ~m] = real[zona & ~m] * 0.5 + 30
    sub = {r: clases[r][y0:y1, x0:x1] & m for r in ROLES}
    img = mapa_clases(rgb_ms[y0:y1, x0:x1], m, sub, alfa=1.0)
    img[~zona] = (img[~zona] * 0.35).astype(np.uint8)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 6))
    axs[0].imshow(real.clip(0, 255).astype(np.uint8), interpolation="nearest")
    axs[0].set_title("Color real", fontsize=10, color=TINTA)
    axs[1].imshow(img, interpolation="nearest")
    axs[1].set_title("Clases (solo máscara evaluada dentro del círculo)", fontsize=10, color=TINTA)
    leyenda(axs[1], sub, int(m.sum()), lb)
    recuadro(axs[0], [f"Píxeles Dañados: {n_dan:,}", f"Totales: {n_tot:,}",
                      f"Severidad: {sev:.2f} %"], fontsize=9)
    recuadro(axs[1], ["Línea Base M1 (Esta Máscara):",
                      f"Verde [{lb['Verde_Hex']}]", f"Amarillo [{lb['Amarillo_Hex']}]",
                      f"Café [{lb['Cafe_Hex']}]",
                      f"círculo {n_circ:,} px; {n_circ - n_tot:,} fuera de la",
                      "máscara evaluada (fondo o no muestreados)"],
             fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{toma} -- S{k} [{criterio}] | centro ({cx}, {cy}), radio {radio} px\n"
                 f"{texto_linea_base(lb)}\n{texto_calculo(n_dan, n_tot, sev)}",
                 fontsize=9.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    guardar_fig(fig, ruta, dpi=110, ajustar=True)


# ==========================================================================
# PROCESO DE UNA TOMA
# ==========================================================================
# ==========================================================================
# CUARTEO: 4 cuadrantes alrededor del centroide de la mascara evaluada
# ==========================================================================
CUADRANTES = ("Q1", "Q2", "Q3", "Q4")   # sup. izq., sup. der., inf. izq., inf. der.
CRITERIO_CENTRO_CUARTEO = "centroide de la mascara evaluada (rarefactada)"


def cuarteo(evaluada, danado):
    """
    Divide la mascara EVALUADA (la rarefactada, la misma de la severidad global) en 4
    cuadrantes con la cruz que pasa por su centroide (cx, cy) = media de X y de Y:
        Q1 = x < cx, y < cy (superior izquierdo)   Q2 = x >= cx, y < cy (superior derecho)
        Q3 = x < cx, y >= cy (inferior izquierdo)  Q4 = x >= cx, y >= cy (inferior derecho)
    La particion es exacta: cada pixel cae en UN cuadrante. Severidad de Q = danados de Q /
    totales de Q x 100; si Q no tiene pixeles es NaN y no entra al promedio.
    El promedio de cuarteo es la media ARITMETICA de las severidades validas: pesa igual a
    los 4 cuadrantes aunque tengan distinto numero de pixeles, asi que NO coincide en
    general con la severidad global (que es la media ponderada por pixeles).
    Solo lee `evaluada` y `danado`: no modifica nada del Nivel 1 ni del Nivel 2.
    """
    ys, xs = np.nonzero(evaluada)
    verificar(len(xs) > 0, "cuarteo sobre una mascara vacia")
    cx, cy = float(xs.mean()), float(ys.mean())
    dan = danado[ys, xs]
    izq, arriba = xs < cx, ys < cy
    selecciones = (arriba & izq, arriba & ~izq, ~arriba & izq, ~arriba & ~izq)
    cuad = OrderedDict()
    for q, sel in zip(CUADRANTES, selecciones):
        n_t, n_d = int(sel.sum()), int((dan & sel).sum())
        cuad[q] = (n_t, n_d, severidad(n_d, n_t))
    # auditoria: particion exacta y recalculo independiente por recorte de la imagen
    # (para columnas/filas enteras, x < cx  <=>  x < ceil(cx))
    verificar(sum(t for t, _, _ in cuad.values()) == len(xs),
              "los cuadrantes no suman los pixeles evaluados")
    verificar(sum(d for _, d, _ in cuad.values()) == int(dan.sum()),
              "los cuadrantes no suman los pixeles danados")
    xc, yc = int(np.ceil(cx)), int(np.ceil(cy))
    m_dan = evaluada & danado
    for q, (sy, sx) in zip(CUADRANTES, ((np.s_[:yc], np.s_[:xc]), (np.s_[:yc], np.s_[xc:]),
                                         (np.s_[yc:], np.s_[:xc]), (np.s_[yc:], np.s_[xc:]))):
        verificar((int(evaluada[sy, sx].sum()), int(m_dan[sy, sx].sum())) == cuad[q][:2],
                  f"{q}: el recorte independiente no reproduce el conteo del cuadrante")
    validas = [s for _, _, s in cuad.values() if not np.isnan(s)]
    prom = float(np.mean(validas)) if validas else float("nan")
    if validas:
        verificar(abs(prom - sum(validas) / len(validas)) < 1e-9,
                  "promedio de cuadrantes mal calculado")
    AUDITORIA["cuarteos"] += 1
    return cx, cy, cuad, prom


def columnas_cuarteo(cx, cy, cuad, prom):
    """Columnas nuevas del CSV (se agregan al final de la fila de la toma)."""
    col = OrderedDict([("Cuarteo_Criterio_Centro", CRITERIO_CENTRO_CUARTEO),
                       ("Cuarteo_Centro_X_px", round(cx, 1)),
                       ("Cuarteo_Centro_Y_px", round(cy, 1))])
    for q, (n_t, n_d, s) in cuad.items():
        col[f"{q}_Pixeles_Totales"] = n_t
        col[f"{q}_Pixeles_Danados"] = n_d
        col[f"{q}_Severidad_pct"] = round(s, 2) if not np.isnan(s) else np.nan
    col["Cuarteo_N_Cuadrantes_Validos"] = sum(not np.isnan(s) for _, _, s in cuad.values())
    col["Severidad_Promedio_Cuadrantes_pct"] = round(prom, 2) if not np.isnan(prom) else np.nan
    return col


def texto_cuarteo(cuad, prom):
    return (" | ".join(f"{q} {d:,}/{t:,}=" + ("NaN" if np.isnan(s) else f"{s:.1f}%")
                       for q, (t, d, s) in cuad.items())
            + f" | Promedio Severidad Cuadrantes: {prom:.2f}%")


def dibujar_cuarteo(ax, cuarteo_toma, x0, y0, color="white"):
    """Cruz punteada por el centroide + etiqueta de cada cuadrante en su esquina."""
    cx, cy, cuad, _ = cuarteo_toma
    estilo = dict(color=color, alpha=0.7, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    ax.axvline(cx - x0, **estilo)
    ax.axhline(cy - y0, **estilo)
    esquinas = {"Q1": (0.01, 0.99, "left", "top"), "Q2": (0.99, 0.99, "right", "top"),
                "Q3": (0.01, 0.01, "left", "bottom"), "Q4": (0.99, 0.01, "right", "bottom")}
    for q, (_, _, s) in cuad.items():
        xa, ya, ha, va = esquinas[q]
        ax.text(xa, ya, f"{q} " + ("NaN" if np.isnan(s) else f"{s:.1f} %"),
                transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color="white", zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.45, lw=0))


def figura_submuestra_cuarteo(toma, mision, grupo, fondo, evaluada, cuarteo_toma, sev_global,
                               ruta):
    """
    PNG dedicado al cuarteo: la mascara evaluada completa (`fondo` = el mismo mapa de
    clases del mapa principal), el centroide (cx, cy) marcado, la cruz que parte la
    imagen en Q1-Q4 y la severidad de cada cuadrante. Solo dibuja: los numeros vienen de
    cuarteo(), no se recalcula nada.
    """
    cx, cy, cuad, prom = cuarteo_toma
    ys, xs = np.nonzero(evaluada)
    y0, y1 = max(0, ys.min() - 60), min(evaluada.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(evaluada.shape[1], xs.max() + 61)
    fig, ax = plt.subplots(figsize=(8.4, 7.6))
    ax.imshow(fondo[y0:y1, x0:x1], interpolation="nearest")
    dibujar_cuarteo(ax, cuarteo_toma, x0, y0, color="#ffd400")
    ax.plot(cx - x0, cy - y0, marker="o", markersize=11, markerfacecolor="#ffd400",
            markeredgecolor="black", markeredgewidth=1.8, zorder=6)
    ax.annotate(f"centro ({cx:.1f}, {cy:.1f})", (cx - x0, cy - y0), xytext=(9, 9),
                textcoords="offset points", fontsize=8.5, color="white", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6, lw=0))
    ax.set_title(f"{toma} ({mision}) -- grupo {grupo}\n"
                 "Cuarteo de la máscara evaluada: cruz por su centroide (media de X e Y)",
                 fontsize=10.5, color=TINTA)
    lineas = [f"Centro (X, Y): ({cx:.1f}, {cy:.1f}) px"]
    for q, (n_t, n_d, s) in cuad.items():
        lineas.append(f"{q}: {n_d:,} / {n_t:,} = " + ("NaN (sin píxeles)" if np.isnan(s)
                                                       else f"{s:.2f} %"))
    lineas += [f"Promedio Severidad Cuadrantes: {prom:.2f}%",
               f"(Severidad global, ponderada por píxel: {sev_global:.2f}%)"]
    recuadro(ax, lineas, fontsize=8.5)
    ax.axis("off")
    fig.tight_layout()
    guardar_fig(fig, ruta, dpi=120, ajustar=True)


def procesar_toma(mascara_id, visita, mision, jpg, preparada, capa, baselines, firmas, lb_tabla,
                  n_sub, coords_19, n_objetivo):
    toma = f"{mascara_id}_{visita}"
    grupo = grupo_de(mascara_id)
    rgb_ms, mascara, inliers, fuera, n_completa = preparada   # mascara YA rarefactada
    nativo = inliers == REGISTRO_RGB_NATIVO
    total = int(mascara.sum())
    verificar(total == n_objetivo, f"{toma}: {total} px evaluados, se esperaban {n_objetivo}")
    centroides = baselines[mascara_id]      # SOLO la linea base de ESTA mascara
    lb = lb_tabla[mascara_id]

    # ---- NIVEL 1 ---------------------------------------------------------------
    clases, d_verde, lab = clasificar(rgb_ms, mascara, centroides)
    enfermo = clases["clorosis"] | clases["necrosis"]
    n_dan = int(np.count_nonzero(enfermo & mascara))
    sev = severidad(n_dan, total)
    auditar_global(mascara_id, mascara, clases, lab, centroides, firmas, n_dan, total, sev)
    firma_n1 = (n_dan, total, sev)
    n_s, n_c, n_n = (int(clases[r].sum()) for r in ROLES)
    print(f"    {inliers}{'' if nativo else ' inliers'} | linea base de {mascara_id} | NIVEL 1: "
          f"{texto_calculo(n_dan, total, sev)}  (clorosis {n_c:,} + necrosis {n_n:,})"
          f" | rarefaccion {total:,}/{n_completa:,} px"
          + (f" | {fuera} px sin color RGB excluidos" if fuera else ""))

    fila = OrderedDict([
        ("Toma", toma), ("Mascara", mascara_id), ("Grupo", grupo), ("Mision", mision),
        ("Visita", visita),
        ("Es_Linea_Base", mision == "M1"), ("Foto_RGB", jpg.name), ("Capa_Mascara_npz", capa),
        ("Inliers_Registro_RGB_MS", inliers),
        ("Marco_Coordenadas", "RGB_nativo" if nativo else "MS"),
        ("LB_Mascara_Origen", f"{mascara_id} (M1)"),
        ("LB_Hex_Verde", lb["Verde_Hex"]), ("LB_Hex_Amarillo", lb["Amarillo_Hex"]),
        ("LB_Hex_Cafe", lb["Cafe_Hex"]),
        ("N1_Pixeles_Mascara_Completa", n_completa),
        ("N1_Fraccion_Rarefaccion", round(total / n_completa, 6)),
        ("N1_Pixeles_Totales", total), ("N1_Pixeles_Danados", n_dan),
        ("N1_Pixeles_Sanos", n_s), ("N1_Pixeles_Clorosis", n_c), ("N1_Pixeles_Necrosis", n_n),
        ("N1_Sano_pct", round(100 * n_s / total, 2)),
        ("N1_Clorosis_pct", round(100 * n_c / total, 2)),
        ("N1_Necrosis_pct", round(100 * n_n / total, 2)),
        (COL_GLOBAL, round(sev, 2)),
        ("N1_DeltaE_medio_al_Verde_Base", round(float(d_verde.mean()), 3)),
    ])

    # ---- NIVEL 2: circulos en las coordenadas EXACTAS del script 19 -------------
    centros, radio, capa_19 = coords_19.get(toma_datos(toma), (None, None, None))
    if centros:
        print(f"    Coordenadas extraídas para {toma} (script 19, capa {capa_19}, radio {radio}): "
              + ", ".join(f"S{k}({cx},{cy})" for k, (cx, cy, _) in enumerate(centros, 1)))
    fila["N2_Origen_Coordenadas"] = CSV_SCRIPT_19.name
    fila["N2_Capa_Mascara_Script_19"] = capa_19
    fila["N2_Radio_Submuestra_px"] = radio
    campos = ("Criterio_Ubicacion", "Centro_X_px", "Centro_Y_px", "Pixeles_Circulo_Geometrico",
              "Pixeles_Totales_Local", "Pixeles_Danados_Local", "Severidad_Local_pct")
    if centros is None:
        print(f"    [ADVERTENCIA] {toma}: sin coordenadas validas en el CSV del script 19 "
              "(falta la toma o hay NaN); se omiten las submuestras, solo Nivel 1")
        for k in range(1, n_sub + 1):
            for campo in campos:
                fila[f"N2_S{k}_{campo}"] = np.nan
        centros = []
    carpeta_sub = CARPETA_SUBMUESTRAS / grupo / mascara_id
    carpeta_sub.mkdir(parents=True, exist_ok=True)
    textos = []
    for k, (cx, cy, criterio) in enumerate(centros, 1):
        circulo = disco(mascara.shape, cx, cy, radio)
        d = circulo & mascara
        n_tot_k = int(np.count_nonzero(d))
        n_dan_k = int(np.count_nonzero(enfermo & d))
        fila[f"N2_S{k}_Criterio_Ubicacion"] = criterio
        fila[f"N2_S{k}_Centro_X_px"] = cx
        fila[f"N2_S{k}_Centro_Y_px"] = cy
        fila[f"N2_S{k}_Pixeles_Circulo_Geometrico"] = int(np.count_nonzero(circulo))
        fila[f"N2_S{k}_Pixeles_Totales_Local"] = n_tot_k
        fila[f"N2_S{k}_Pixeles_Danados_Local"] = n_dan_k
        if n_tot_k == 0:
            print(f"    [ADVERTENCIA] {toma} S{k}: el circulo clonado no contiene pixeles de "
                  f"mascara evaluada (capa '{capa}'); severidad local = NaN")
            fila[f"N2_S{k}_Severidad_Local_pct"] = np.nan
            textos.append(f"S{k} sin mascara")
            continue
        sev_k = severidad(n_dan_k, n_tot_k)
        auditar_local(mascara, enfermo, circulo, d, n_dan_k, n_tot_k, sev_k)
        AUDITORIA["submuestras"] += 1
        fila[f"N2_S{k}_Severidad_Local_pct"] = round(sev_k, 2)
        textos.append(f"S{k} ({cx},{cy}) {n_dan_k:,}/{n_tot_k:,}={sev_k:.1f}%")
        figura_submuestra(toma, k, criterio, rgb_ms, mascara, clases, cx, cy, radio,
                          n_dan_k, n_tot_k, int(np.count_nonzero(circulo)), sev_k, lb,
                          carpeta_sub / f"{toma}_S{k}.png")
    if centros:
        print(f"    NIVEL 2 (anclado al 19, radio {radio}): " + " | ".join(textos))

    verificar((int(np.count_nonzero(enfermo & mascara)), int(np.count_nonzero(mascara)),
               severidad(int(np.count_nonzero(enfermo & mascara)),
                         int(np.count_nonzero(mascara)))) == firma_n1,
              "el calculo de submuestras altero la severidad global")

    # ---- CUARTEO: 4 cuadrantes alrededor del centroide (se AGREGA; no toca N1 ni N2) ---
    cuarteo_toma = cuarteo(mascara, enfermo & mascara)
    fila.update(columnas_cuarteo(*cuarteo_toma))
    print(f"    CUARTEO (centro {cuarteo_toma[0]:.1f},{cuarteo_toma[1]:.1f}): "
          + texto_cuarteo(*cuarteo_toma[2:]))
    verificar((int(np.count_nonzero(enfermo & mascara)), int(np.count_nonzero(mascara)),
               severidad(int(np.count_nonzero(enfermo & mascara)),
                         int(np.count_nonzero(mascara)))) == firma_n1,
              "el cuarteo altero la severidad global")
    AUDITORIA["tomas"] += 1

    carpeta_mapa = CARPETA_MAPAS / grupo / mascara_id
    carpeta_mapa.mkdir(parents=True, exist_ok=True)
    figura_mascara(toma, mision, grupo, rgb_ms, mascara, clases, centros, radio or 0, n_dan,
                   total, sev, n_completa, lb,
                   carpeta_mapa / f"{toma}_mapa_severidad_lineabase.png",
                   "RGB nativo, sin homografía" if nativo else "RGB registrado al marco MS")
    (CARPETA_CUARTEO / grupo).mkdir(parents=True, exist_ok=True)
    figura_submuestra_cuarteo(toma, mision, grupo, mapa_clases(rgb_ms, mascara, clases), mascara,
                              cuarteo_toma, sev, CARPETA_CUARTEO / grupo / f"{toma}_cuarteo.png")
    return fila


# ==========================================================================
# FIGURAS COMPARATIVAS
# ==========================================================================
def estilo_ejes(ax):
    ax.grid(axis="y", color=REJILLA, linewidth=0.8, zorder=0)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.tick_params(axis="y", colors=TINTA_SECUNDARIA, length=0)


def figura_lineas_base(tabla, grupo):
    """Una fila por mascara DEL GRUPO: los 3 colores de SU linea base M1, con hex y LAB."""
    n = len(tabla)
    fig, axs = plt.subplots(n, 3, figsize=(11, 1.25 * n + 0.8))
    axs = np.atleast_2d(axs)
    for i, (_, f) in enumerate(tabla.iterrows()):
        for j, r in enumerate(ROLES):
            ax = axs[i, j]
            pre = CORTO_ROL[r]
            ax.add_patch(plt.Rectangle((0, 0), 0.32, 1, color=f[f"{pre}_Hex"]))
            ax.text(0.36, 0.5, f"{f['Mascara'] if j == 0 else ''}{' -- ' if j == 0 else ''}"
                    f"{pre} {f[f'{pre}_Hex']}\nLAB ({f[f'{pre}_L']:.1f}, {f[f'{pre}_a']:.1f}, "
                    f"{f[f'{pre}_b']:.1f})\nh_ab {f[f'{pre}_h_ab_grados']:.0f}°, "
                    f"C* {f[f'{pre}_Croma']:.1f} -> {f[f'{pre}_Tono_Real_LAB']}\n"
                    f"{f[f'{pre}_Grupo_HSV_M1_pct']:.1f} % de su M1"
                    + (" [RESPALDO]" if f[f"{pre}_Origen"].startswith("RESPALDO") else ""),
                    va="center", ha="left", fontsize=8, color=TINTA, linespacing=1.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
    fig.suptitle(f"Línea base M1 INDIVIDUAL por máscara -- grupo {grupo} -- grupos HSV del "
                 "script 19, promedio CIELAB de cada grupo", fontsize=11, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    guardar_fig(fig, CARPETA_FIGURAS / grupo / f"linea_base_M1_{grupo}.png", dpi=130)


def grafica_general(df, misiones, grupo):
    """Grafica general EXCLUSIVA de un grupo (Nacional o CCN51)."""
    d = df[df.Grupo == grupo]
    mascaras = sorted(d["Mascara"].unique(), key=clave_taxonomica)
    verificar(all(grupo_de(m) == grupo for m in mascaras), f"mascara ajena en la grafica {grupo}")
    n_px = int(d["N1_Pixeles_Totales"].iloc[0])
    ancho = 0.8 / len(misiones)
    x = np.arange(len(mascaras))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.55 * len(mascaras) + 2.5), 5))
    for j, (mision, visita) in enumerate(misiones.items()):
        filas = [d[(d.Mascara == m) & (d.Mision == mision)] for m in mascaras]
        verificar(all(len(f) <= 1 for f in filas), "toma duplicada en la tabla")
        if not any(len(f) for f in filas):
            continue
        sub = pd.concat([f for f in filas if len(f)])
        pos = [x[i] + (j - (len(misiones) - 1) / 2) * ancho for i, f in enumerate(filas) if len(f)]
        etiqueta = f"{mision} ({visita})" + (" -- línea base" if j == 0 else "") \
            + (" -- solo RGB" if (sub["Marco_Coordenadas"] == "RGB_nativo").all() else "")
        barras = ax.bar(pos, sub[COL_GLOBAL].to_numpy(), width=ancho * 0.92,
                        color=TONOS_MISION[j], label=etiqueta, zorder=2)
        auditar_barras(barras, sub)
        for b in barras:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7, color=TINTA_SECUNDARIA)
    # referencia: severidad de la M1 de cada mascara, punteada sobre su grupo de barras
    for i, m in enumerate(mascaras):
        m1 = d[(d.Mascara == m) & d.Es_Linea_Base]
        if len(m1):
            ax.hlines(m1[COL_GLOBAL].iloc[0], x[i] - 0.42, x[i] + 0.42, colors=TINTA_SECUNDARIA,
                      linewidth=1, linestyles="--", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(mascaras, fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_ylabel("Severidad global (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_title(f"Severidad global, grupo {grupo} -- línea base M1 individual por máscara -- "
                 f"{len(mascaras)} máscaras × {len(misiones)} misiones, {n_px:,} px cada una",
                 fontsize=11, color=TINTA, loc="left")
    estilo_ejes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_ylim(0, d[COL_GLOBAL].max() * 1.35)
    fig.text(0.01, 0.01, f"Máscara .npz: {d['Capa_Mascara_npz'].iloc[0]}, rarefactada a {n_px:,} px  |  "
             "cada máscara con SU línea base: compararla consigo misma  |  punteada = su M1  |  "
             "M4 solo RGB  |  exploratorio", fontsize=7.5, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / grupo / f"severidad_general_lineabase_{grupo}.png", dpi=140)


def grafica_evolucion(d, mascara_id):
    grupo = grupo_de(mascara_id)
    d = d.sort_values("Visita")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    x = np.arange(len(d))
    vals = d[COL_GLOBAL].to_numpy()
    barras = ax.bar(x, vals, width=0.55, color=TONOS_MISION[:len(d)], zorder=2)
    auditar_barras(barras, d)
    if d["Es_Linea_Base"].iloc[0]:
        ax.axhline(vals[0], color=TINTA_SECUNDARIA, linewidth=1, linestyle="--", zorder=3)
    for xi, v, cambio in zip(x, vals, d["N1_Cambio_vs_M1_pts"]):
        extra = "" if xi == 0 or pd.isna(cambio) else f"\n({cambio:+.2f} pts vs M1)"
        ax.text(xi, v, f"{v:.2f} %{extra}", ha="center", va="bottom", fontsize=9,
                color=TINTA, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}{' (solo RGB)' if mc == 'RGB_nativo' else ''}"
                        f"\n{v}" for m, v, mc in zip(d["Mision"], d["Visita"], d["Marco_Coordenadas"])],
                       fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_ylabel("Severidad global (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_ylim(0, max(vals.max() * 1.3, 1))
    f = d.iloc[0]
    # hexadecimales de SU M1: se leen de la fila de linea base y se exige que todas las
    # filas de la mascara lleven la misma (solo lectura del DataFrame, nada se recalcula)
    col_hex = ("LB_Hex_Verde", "LB_Hex_Amarillo", "LB_Hex_Cafe")
    base = d[d["Es_Linea_Base"]]
    verificar(len(base) == 1, f"{mascara_id}: se esperaba exactamente una fila M1 de linea base")
    hexes = [base.iloc[0][c] for c in col_hex]
    verificar(bool((d[list(col_hex)] == hexes).all().all()),
              f"{mascara_id}: filas con linea base distinta de la de su M1")
    ax.set_title(f"Evolución de la severidad -- {mascara_id} ({grupo})",
                 fontsize=10, color=TINTA, loc="left", pad=26)
    piezas = [TextArea("Colores Base (Su M1):", textprops=dict(fontsize=8.5, color=TINTA,
                                                                fontweight="bold"))]
    for i, (nombre, hx) in enumerate(zip(("Verde", "Amarillo", "Café"), hexes)):
        piezas += [TextArea(("  |  " if i else "  ") + nombre,
                            textprops=dict(fontsize=8.5, color=TINTA)),
                   TextArea("■", textprops=dict(fontsize=11, color=hx)),
                   TextArea(hx, textprops=dict(fontsize=8.5, color=TINTA, family="monospace"))]
    caja = AnchoredOffsetbox(loc="lower left", child=HPacker(children=piezas, pad=0, sep=3,
                                                             align="baseline"),
                             bbox_to_anchor=(0, 1.01), bbox_transform=ax.transAxes,
                             frameon=True, pad=0.3, borderpad=0)
    caja.patch.set(facecolor="#f4f3ef", edgecolor=TINTA_SECUNDARIA, linewidth=0.6)
    ax.add_artist(caja)
    estilo_ejes(ax)
    fig.text(0.01, 0.01, f"línea discontinua = severidad de la propia M1  |  "
             f"{int(f['N1_Pixeles_Totales']):,} px por toma (rarefacción)",
             fontsize=7.5, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / grupo / f"Evolucion_M1_Base_{mascara_id}.png", dpi=140)


COLUMNAS_META_CUARTEO = ["Toma", "Mascara", "Grupo", "Mision", "Visita"]
# paleta categorica validada (validate_palette.js, modo claro: CVD peor par 9.1, vision
# normal 22.9). Aqua y amarillo quedan bajo 3:1 contra el fondo: por eso cada Q lleva
# ademas un marcador distinto y la tabla evolucion_cuarteo_<grupo>.csv da los valores.
ESTILO_CUADRANTE = {"Q1": ("#2a78d6", "o"), "Q2": ("#eb6834", "s"),
                    "Q3": ("#1baf7a", "^"), "Q4": ("#eda100", "D")}
NOMBRE_CUADRANTE = {"Q1": "Q1 sup. izq.", "Q2": "Q2 sup. der.",
                    "Q3": "Q3 inf. izq.", "Q4": "Q4 inf. der."}


def tabla_cuarteo(d):
    """Sub-tabla SOLO de cuarteo: metadata basica + todas las columnas de columnas_cuarteo()."""
    cols = [c for c in d.columns
            if c.startswith("Cuarteo_") or c[:3] in {f"{q}_" for q in CUADRANTES}
            or c == "Severidad_Promedio_Cuadrantes_pct"]
    verificar(all(f"{q}_Severidad_pct" in cols for q in CUADRANTES)
              and "Severidad_Promedio_Cuadrantes_pct" in cols,
              "faltan columnas de cuarteo en la tabla general")
    return d[COLUMNAS_META_CUARTEO + cols].reset_index(drop=True)


def grafica_evolucion_cuarteo(df_mascara, mascara_id):
    """
    Evolucion por mision de la severidad de cada cuadrante (Q1-Q4) de UNA mascara, con
    el promedio de cuadrantes punteado. Lineas y no barras agrupadas: 4 series x 3-4
    misiones se leen mejor como trayectorias. Solo lee el DataFrame entregado.
    """
    grupo = grupo_de(mascara_id)
    d = df_mascara.sort_values("Visita")
    verificar(bool((d["Mascara"] == mascara_id).all()), f"{mascara_id}: filas ajenas en el cuarteo")
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for q in CUADRANTES:
        color, marcador = ESTILO_CUADRANTE[q]
        ax.plot(x, d[f"{q}_Severidad_pct"].to_numpy(), color=color, marker=marcador,
                markersize=7, linewidth=2, label=NOMBRE_CUADRANTE[q], zorder=3)
    prom = d["Severidad_Promedio_Cuadrantes_pct"].to_numpy()
    ax.plot(x, prom, color=TINTA, linewidth=2, linestyle=":", marker="o", markersize=4,
            label="Promedio de cuadrantes", zorder=4)
    ax.set_xticks(x)
    # el valor del promedio va bajo cada mision, no sobre el punto: asi no tapa marcadores
    ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}{' (solo RGB)' if mc == 'RGB_nativo' else ''}"
                        f"\n{v}\nprom. " + ("NaN" if np.isnan(p) else f"{p:.1f} %")
                        for m, v, mc, p in zip(d["Mision"], d["Visita"], d["Marco_Coordenadas"], prom)],
                       fontsize=9, color=TINTA_SECUNDARIA)
    vals = d[[f"{q}_Severidad_pct" for q in CUADRANTES]].to_numpy(dtype=float)
    ax.set_ylim(0, max(np.nanmax(vals) * 1.15, 1))
    ax.set_xlim(-0.3, len(d) - 0.7)
    ax.set_ylabel("Severidad (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_title(f"Evolución del cuarteo -- {mascara_id} ({grupo})",
                 fontsize=10, color=TINTA, loc="left")
    estilo_ejes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.01, 0.01, "cruz por el centroide de la máscara evaluada  |  "
             f"{int(d['N1_Pixeles_Totales'].iloc[0]):,} px por toma (rarefacción por grupo)\n"
             "promedio = media aritmética de los Q válidos (no es la severidad global)",
             fontsize=7, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / grupo / "cuarteo" / f"Evolucion_Cuarteo_{mascara_id}.png",
                dpi=140)


def graficar_barras_cuarteo_por_planta(df_grupo):
    """
    Barras agrupadas, una figura por mascara del grupo: en cada mision, Q1-Q4 lado a lado
    y un segmento discontinuo con la severidad GLOBAL de la hoja entera (N1, ponderada por
    pixel) de esa fecha. Complementa a grafica_evolucion_cuarteo() (lineas): aqui se
    compara mejor la magnitud de los cuadrantes dentro de UNA fecha. Solo lee el DataFrame.
    """
    for mascara_id, dm in df_grupo.groupby("Mascara", sort=False):
        grupo = grupo_de(mascara_id)
        verificar(bool((dm["Grupo"] == grupo).all()), f"{mascara_id}: filas de otro grupo en las barras")
        d = dm.sort_values("Visita")
        x = np.arange(len(d))
        ancho = 0.8 / len(CUADRANTES)
        fig, ax = plt.subplots(figsize=(max(7.6, 1.9 * len(d) + 3.2), 4.8))
        for j, q in enumerate(CUADRANTES):
            vals = d[f"{q}_Severidad_pct"].to_numpy(dtype=float)
            barras = ax.bar(x + (j - (len(CUADRANTES) - 1) / 2) * ancho, np.nan_to_num(vals),
                            width=ancho, color=ESTILO_CUADRANTE[q][0], edgecolor="white",
                            linewidth=1.5, label=NOMBRE_CUADRANTE[q], zorder=2)
            for b, v in zip(barras, vals):   # la barra dibuja exactamente el valor del CSV
                verificar(np.isnan(v) or abs(b.get_height() - v) < 1e-9,
                          f"{mascara_id} {q}: altura de barra distinta del CSV")
        glob = d[COL_GLOBAL].to_numpy(dtype=float)
        ax.hlines(glob, x - 0.44, x + 0.44, colors=TINTA, linewidth=2, linestyles="--", zorder=3,
                  label="Severidad global (hoja entera)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}{' (solo RGB)' if mc == 'RGB_nativo' else ''}"
                            f"\n{v}\nglobal {g:.1f} %"
                            for m, v, mc, g in zip(d["Mision"], d["Visita"], d["Marco_Coordenadas"], glob)],
                           fontsize=9, color=TINTA_SECUNDARIA)
        tope = np.nanmax(np.r_[d[[f"{q}_Severidad_pct" for q in CUADRANTES]].to_numpy(dtype=float).ravel(),
                               glob])
        ax.set_ylim(0, max(tope * 1.15, 1))
        ax.set_ylabel("Severidad (%)", fontsize=10, color=TINTA_SECUNDARIA)
        ax.set_title(f"Severidad por cuadrante -- {mascara_id} ({grupo})",
                     fontsize=10, color=TINTA, loc="left")
        estilo_ejes(ax)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.text(0.01, 0.01, "cruz por el centroide de la máscara evaluada  |  "
                 f"{int(d['N1_Pixeles_Totales'].iloc[0]):,} px por toma (rarefacción por grupo)\n"
                 "discontinua = severidad global ponderada por píxel (no es el promedio de cuadrantes)",
                 fontsize=7, color=TINTA_SECUNDARIA)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        carpeta = CARPETA_FIGURAS / grupo / "cuarteo"
        carpeta.mkdir(parents=True, exist_ok=True)
        guardar_fig(fig, carpeta / f"barras_{mascara_id}.png", dpi=140)


def resumen_por_grupo(df):
    """Estadistica de la severidad global por grupo y mision (unidad = mascara)."""
    r = (df.groupby(["Grupo", "Mision"])
         .agg(N_Mascaras=("Mascara", "nunique"),
              Pixeles_por_Mascara=("N1_Pixeles_Totales", "first"),
              Severidad_Media_pct=(COL_GLOBAL, "mean"),
              Severidad_Mediana_pct=(COL_GLOBAL, "median"),
              Severidad_SD_pct=(COL_GLOBAL, "std"),
              Severidad_Min_pct=(COL_GLOBAL, "min"),
              Severidad_Max_pct=(COL_GLOBAL, "max"),
              Cambio_vs_M1_Medio_pts=("N1_Cambio_vs_M1_pts", "mean"),
              Cambio_vs_M1_SD_pts=("N1_Cambio_vs_M1_pts", "std"))
         .reset_index())
    r["Grupo"] = pd.Categorical(r["Grupo"], categories=list(GRUPOS), ordered=True)
    r = r.sort_values(["Grupo", "Mision"]).reset_index(drop=True)
    r["Grupo"] = r["Grupo"].astype(str)
    orden = [list(GRUPOS).index(g) for g in r["Grupo"]]
    verificar(orden == sorted(orden), "resumen por grupo fuera del orden Nacional -> CCN51")
    return r.round(3)


def auditar_coordenadas_19(df, n_sub):
    """Los centros y el radio del CSV del 20 deben ser identicos a los del CSV del 19."""
    d19 = pd.read_csv(CSV_SCRIPT_19, encoding="utf-8-sig").set_index("Toma")
    n = 0
    for _, f in df.iterrows():
        t19 = toma_datos(f["Toma"])
        if t19 not in d19.index or pd.isna(f.get("N2_S1_Centro_X_px")):
            continue
        g = d19.loc[t19]
        verificar(f["N2_Radio_Submuestra_px"] == g["Radio_Submuestra_px"],
                  f"{f['Toma']}: radio distinto al del script 19")
        for k in range(1, n_sub + 1):
            for e in "XY":
                verificar(f[f"N2_S{k}_Centro_{e}_px"] == g[f"S{k}_Centro_{e}_px"],
                          f"{f['Toma']} S{k}: coordenada {e} distinta a la del script 19")
            verificar(f[f"N2_S{k}_Criterio_Ubicacion"] == CRITERIO_CLONADO,
                      f"{f['Toma']} S{k}: criterio de ubicacion no es {CRITERIO_CLONADO}")
            n += 1
    print(f"  [OK] Coordenadas IDENTICAS a las del script 19: {n} submuestras "
          f"(centro X, centro Y y radio), criterio '{CRITERIO_CLONADO}'")


def comparar_con_script_19(df, capa):
    """La mascara COMPLETA (antes de rarefactar) debe tener el mismo total que la del 19."""
    print("\n=== VERIFICACION contra el script 19 ===")
    d19 = pd.read_csv(CSV_SCRIPT_19, encoding="utf-8-sig")
    capas_19 = set(d19["Capa_Mascara_npz"])
    if capas_19 != {capa}:
        print(f"  [aviso] el 19 se corrio con capa {sorted(capas_19)} y el 20 con '{capa}': "
              "la mascara no es comparable pixel a pixel")
        return
    m = df.assign(Toma=df["Toma"].map(toma_datos)).merge(
        d19[["Toma", "Pixeles_Totales_Planta"]], on="Toma", how="outer")
    iguales = (m["N1_Pixeles_Mascara_Completa"] == m["Pixeles_Totales_Planta"])
    verificar(bool(iguales.all()),
              "la mascara del 20 difiere de la del 19 en: " + ", ".join(m.loc[~iguales, "Toma"]))
    print(f"  [OK] Mascara completa IDENTICA a la del script 19 (capa '{capa}'): "
          f"{int(iguales.sum())}/{len(m)} tomas con el mismo total de pixeles antes de rarefactar")


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # consola de Windows (cp1252) y acentos
    ap = argparse.ArgumentParser(
        description="Severidad por color con linea base M1 individual por mascara (CIELAB), "
                    "N pixeles constante y salidas por grupo Nacional / CCN51.")
    ap.add_argument("--capa", default=CAPA_DEFAULT,
                    help=f"capa del .npz que define la mascara (default {CAPA_DEFAULT})")
    ap.add_argument("--n-submuestras", type=int, default=N_SUBMUESTRAS_DEFAULT)
    ap.add_argument("--n-pixeles", type=int, default=None,
                    help="pixeles por mascara tras la rarefaccion, comun a ambos grupos "
                         "(default: la mascara mas chica DE CADA grupo; no puede superarla)")
    args = ap.parse_args()

    limpiar_salidas_previas()
    coords_19 = cargar_coordenadas_19(args.n_submuestras)
    n_ok = sum(c[0] is not None for c in coords_19.values())
    capas_19 = sorted({c[2] for c in coords_19.values()})
    print(f"\n  [OK] Submuestras ANCLADAS a las coordenadas del CSV del script 19: "
          f"{n_ok}/{len(coords_19)} tomas con S1-S{args.n_submuestras} validas")
    if capas_19 != [args.capa]:
        print(f"  [aviso] las coordenadas del 19 vienen de la capa {capas_19} y el 20 usa "
              f"'{args.capa}': mismo marco MS, pero el 19 las dirigio al dano de SU mascara")

    tomas = listar_tomas()          # lee de las carpetas planta_XX
    if not tomas:
        sys.exit(f"No hay tomas con foto RGB + banda G + .npz ({rutas.DATOS}, {CARPETA_NPZ})")
    visitas = sorted({v for _, v, *_ in tomas})
    misiones = OrderedDict((f"M{i}", v) for i, v in enumerate(visitas, 1))
    mision_de = {v: m for m, v in misiones.items()}
    print(f"  {len(tomas)} tomas | misiones: " + ", ".join(f"{m}={v}" for m, v in misiones.items()))
    print("  [OK] Mascara: cargar_npz / registrar_rgb_a_ms / rgb_al_marco_ms copiadas del 19")
    print("  [OK] Entrenamiento de Linea Base GUIADO POR HSV, INDIVIDUAL POR MASCARA: "
          "clasificar_salud del script 19 sobre la M1 de cada mascara")
    print(f"       SANO_H={S19.SANO_H}, SANO_S_MIN={S19.SANO_S_MIN}, SANO_V_MIN={S19.SANO_V_MIN} | "
          f"CLOROSIS_H={S19.CLOROSIS_H}, CLOROSIS_S_MIN={S19.CLOROSIS_S_MIN}, "
          f"CLOROSIS_V_MIN={S19.CLOROSIS_V_MIN} | necrosis = residuo")

    # ---- PREPARACION: todas las tomas, luego N por grupo y rarefaccion ------------
    print("\n=== PREPARACION de las mascaras (registro RGB -> MS) ===")
    preparadas, por_mascara, grupo_toma = OrderedDict(), OrderedDict(), {}
    # orden de proceso ESTRICTO (Nacional 01-05 -> CCN51 06-08, luego visita), sin
    # depender del orden alfabetico del glob. La rarefaccion no depende del orden:
    # su semilla es fija + crc32 de la toma.
    tomas = sorted(tomas, key=lambda t: (clave_taxonomica(id_mascara(t[0])), t[1]))
    for planta, visita, jpg, g, npz in tomas:
        mascara_id = id_mascara(planta)
        toma = f"{mascara_id}_{visita}"
        print(f"  -- {toma} ({mision_de[visita]}, grupo {grupo_de(mascara_id)})")
        try:
            preparadas[toma] = preparar_toma(jpg, g, npz, args.capa)
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"    [ERROR] {e}; se omite la toma")
            continue
        grupo_toma[toma] = grupo_de(mascara_id)
        por_mascara.setdefault(mascara_id, []).append((visita, jpg))
    if not preparadas:
        sys.exit("No se pudo preparar ninguna toma")
    completos = {t: int(p[1].sum()) for t, p in preparadas.items()}
    print("\n=== ESCALAMIENTO: rarefaccion uniforme, N INDEPENDIENTE por grupo biologico ===")
    n_grupo = n_objetivo_por_grupo(completos, grupo_toma, args.n_pixeles)
    for toma, (rgb, masc, inl, fuera) in preparadas.items():
        preparadas[toma] = (rgb, rarefaccionar(masc, n_grupo[grupo_toma[toma]], toma), inl, fuera,
                            completos[toma])

    baselines, firmas, lb_tabla, filas = {}, {}, {}, []
    for mascara_id in sorted(por_mascara, key=clave_taxonomica):
        lista = sorted(por_mascara[mascara_id])            # por visita
        grupo = grupo_de(mascara_id)
        print(f"\n=== {mascara_id} ({grupo}): LINEA BASE INDIVIDUAL (su Mision 1, "
              f"{misiones['M1']}) ===")
        toma_m1 = f"{mascara_id}_{misiones['M1']}"
        if toma_m1 not in preparadas:
            print(f"  [ADVERTENCIA] {mascara_id} no tiene toma valida de la Mision 1: sin linea "
                  "base, se omiten sus tomas")
            continue
        rgb_m1, masc_m1 = preparadas[toma_m1][:2]
        centroides, fila_lb = extraer_linea_base_planta(mascara_id, rgb_m1, masc_m1)
        # la funcion (compartida con el script 23) rotula "Planta"/"Pixeles_M1": se renombra aqui
        fila_lb = OrderedDict([("Mascara", mascara_id), ("Grupo", grupo)]
                              + [(k, v.replace("_planta", "_mascara") if isinstance(v, str) else v)
                                 for k, v in fila_lb.items() if k != "Planta"])
        baselines[mascara_id] = centroides
        firmas[mascara_id] = firma(centroides)
        lb_tabla[mascara_id] = fila_lb
        print(f"  {texto_linea_base(fila_lb)}  ({fila_lb['Pixeles_M1']:,} px de M1, rarefactada)")
        print("  grupos HSV del 19 en su M1: " + " | ".join(
            f"{CORTO_ROL[r]} {fila_lb[CORTO_ROL[r] + '_Pixeles_Grupo_HSV_M1']:,} px "
            f"({fila_lb[CORTO_ROL[r] + '_Grupo_HSV_M1_pct']:.1f} %)" for r in ROLES))
        for r in ROLES:
            pre = CORTO_ROL[r]
            if fila_lb[f"{pre}_Origen"].startswith("RESPALDO"):
                print(f"    [RESPALDO] grupo '{pre}' vacio en la M1 de {mascara_id}: se usa el "
                      f"color teorico del script 19 ({fila_lb[f'{pre}_Hex']})")
            tono = fila_lb[f"{pre}_Tono_Real_LAB"]
            esperado = {"sano": ("verde",),
                        "clorosis": ("amarillo", "oliva (amarillo-verdoso)", "cafe/naranja"),
                        "necrosis": ("oscuro", "cafe/naranja")}[r]
            if tono not in esperado:
                print(f"    [AVISO] '{pre}' {fila_lb[f'{pre}_Hex']} es en realidad '{tono}' "
                      f"(h_ab {fila_lb[f'{pre}_h_ab_grados']:.0f}°, C* "
                      f"{fila_lb[f'{pre}_Croma']:.1f})")

        for visita, jpg in lista:
            toma = f"{mascara_id}_{visita}"
            print(f"  -- {toma} ({mision_de[visita]})")
            try:
                filas.append(procesar_toma(mascara_id, visita, mision_de[visita], jpg,
                                           preparadas[toma], args.capa, baselines, firmas,
                                           lb_tabla, args.n_submuestras, coords_19,
                                           n_grupo[grupo]))
            except ErrorAuditoria:
                raise
            except (RuntimeError, KeyError, ValueError) as e:
                print(f"    [ERROR] {e}; se omite la toma")

    if not filas:
        sys.exit("No se proceso ninguna toma")
    tabla_lb = ordenar_taxonomico(pd.DataFrame(list(lb_tabla.values())))
    guardar_csv(tabla_lb, CARPETA_TABLAS / "linea_base_M1_mascaras.csv")

    df = ordenar_taxonomico(pd.DataFrame(filas), extra=("Visita",))
    ref = df[df.Es_Linea_Base].set_index("Mascara")[COL_GLOBAL]
    cambio = (df[COL_GLOBAL] - df["Mascara"].map(ref)).round(2)
    df.insert(df.columns.get_loc(COL_GLOBAL) + 1, "N1_Cambio_vs_M1_pts", cambio)
    ruta_csv = CARPETA_TABLAS / "comparativo_severidad_lineabase_mascaras.csv"
    guardar_csv(df, ruta_csv)
    df = pd.read_csv(ruta_csv, encoding="utf-8-sig")   # se grafica lo que se entrega
    verificar(bool((df["N1_Pixeles_Totales"] == df["Grupo"].map(n_grupo)).all()),
              "alguna toma no se evaluo con el N de su grupo")
    resumen = resumen_por_grupo(df)
    guardar_csv(resumen, CARPETA_TABLAS / "resumen_severidad_por_grupo.csv")

    comparar_con_script_19(df, args.capa)
    auditar_coordenadas_19(df, args.n_submuestras)
    for grupo in GRUPOS:
        d = df[df.Grupo == grupo]
        if d.empty:
            print(f"  [aviso] grupo {grupo} sin tomas procesadas")
            continue
        (CARPETA_TABLAS / grupo).mkdir(parents=True, exist_ok=True)
        (CARPETA_FIGURAS / grupo).mkdir(parents=True, exist_ok=True)
        guardar_csv(d, CARPETA_TABLAS / grupo / f"comparativo_severidad_lineabase_{grupo}.csv")
        lb_g = tabla_lb[tabla_lb.Grupo == grupo]
        guardar_csv(lb_g, CARPETA_TABLAS / grupo / f"linea_base_M1_{grupo}.csv")
        guardar_csv(tabla_cuarteo(d), CARPETA_TABLAS / grupo / f"evolucion_cuarteo_{grupo}.csv")
        figura_lineas_base(lb_g, grupo)
        grafica_general(df, misiones, grupo)
        (CARPETA_FIGURAS / grupo / "cuarteo").mkdir(parents=True, exist_ok=True)
        for mascara_id, dm in d.groupby("Mascara", sort=False):   # d ya viene ordenado
            grafica_evolucion(dm, mascara_id)
            grafica_evolucion_cuarteo(dm, mascara_id)
        graficar_barras_cuarteo_por_planta(d)

    # ---- REPORTE FINAL ---------------------------------------------------------
    print("\n" + "=" * 78 + "\nREPORTE FINAL\n" + "=" * 78)
    print("\nN constante por mascara DENTRO de cada grupo (rarefaccion uniforme, semilla "
          f"{SEMILLA_RAREFACCION} + crc32 de la toma):")
    for grupo, n in n_grupo.items():
        print(f"  n_objetivo_{grupo}: {n:,} px")
    print("\nLinea base M1 INDIVIDUAL detectada para cada mascara (CIELAB):")
    print(f"  {'Mascara':<11} {'Grupo':<9} {'Verde':>8} {'Amarillo':>9} {'Cafe':>8}   tono real (LAB)")
    for _, f in tabla_lb.iterrows():
        print(f"  {f['Mascara']:<11} {f['Grupo']:<9} {f['Verde_Hex']:>8} {f['Amarillo_Hex']:>9} "
              f"{f['Cafe_Hex']:>8}   {f['Verde_Tono_Real_LAB']} / {f['Amarillo_Tono_Real_LAB']} / "
              f"{f['Cafe_Tono_Real_LAB']}")
    for grupo in GRUPOS:
        piv = df[df.Grupo == grupo].pivot(index="Mascara", columns="Mision", values=COL_GLOBAL)
        if piv.empty:
            continue
        piv = piv.loc[sorted(piv.index, key=clave_taxonomica), sorted(piv.columns)]
        print(f"\nSeveridad global -- grupo {grupo} ({' / '.join(piv.columns)}):")
        for mascara_id, r in piv.iterrows():
            print(f"  {mascara_id}: " + " / ".join(f"{r[m]:6.2f} %" for m in piv.columns))
    print("\nResumen por grupo (unidad = mascara):")
    print(resumen[["Grupo", "Mision", "N_Mascaras", "Severidad_Media_pct", "Severidad_SD_pct",
                   "Cambio_vs_M1_Medio_pts"]].to_string(index=False))
    print(f"\n[OK] AUDITORIA MATEMATICA EXITOSA: {AUDITORIA['chequeos']:,} verificaciones, 0 fallos")
    print(f"  - Rarefaccion: {AUDITORIA['rarefacciones']} mascaras con EXACTAMENTE el N de su "
          "grupo (" + ", ".join(f"{g} {n:,} px" for g, n in n_grupo.items())
          + "), todos dentro de su mascara original")
    print(f"  - Lineas base: {AUDITORIA['lineas_base']} mascaras, cada una SOLO con su M1 "
          "rarefactada")
    print(f"  - Nivel 1: {AUDITORIA['tomas']} tomas; cada toma clasificada con la linea base de "
          "SU mascara (hash), pixel -> centroide mas cercano, clases disjuntas = mascara")
    print(f"  - Nivel 2: {AUDITORIA['submuestras']} submuestras en las coordenadas del script 19")
    print(f"  - Cuarteo: {AUDITORIA['cuarteos']} tomas en 4 cuadrantes por el centroide; "
          "particion exacta y recuento independiente por recorte")
    print(f"  - Graficas: {AUDITORIA['barras']} barras == {COL_GLOBAL} recalculada desde pixeles")
    print(f"\nLimpieza previa: {sum(LIMPIADOS.values())} archivos viejos eliminados")
    print(f"\nArchivos generados: {len(ESCRITOS)}  -- raiz: {CARPETA_SALIDA}")
    grupos = OrderedDict()
    for r in ESCRITOS:
        grupos.setdefault(r.parent, []).append(r.name)
    for carpeta, nombres in grupos.items():
        rel = carpeta.relative_to(CARPETA_SALIDA)
        if len(nombres) <= 10:
            print(f"  * {rel}/")
            for n in nombres:
                print(f"      - {n}")
        else:
            print(f"  * {rel}/  ({len(nombres)}: {nombres[0]} ... {nombres[-1]})")


if __name__ == "__main__":
    main()
