"""
21_severidad_gndvi_lineabase.py
===============================
Script INDEPENDIENTE y exploratorio: severidad foliar por GNDVI con un umbral
de LINEA BASE INDIVIDUAL POR PLANTA = mediana del GNDVI de su Mision 1.

No importa ni modifica ningun script numerado (19 y 20 intactos). Del 19 solo
LEE su CSV de submuestras; las funciones de mascara/geometria estan copiadas.
`rutas.py` se usa solo para saber DONDE estan las cosas. Todo lo que escribe
queda dentro de `salidas/severidad_gndvi_lineabase_m1/`.

--------------------------------------------------------------------------
DE DONDE SALE EL GNDVI -- el cubo, no los TIFF crudos
--------------------------------------------------------------------------
Las mascaras .npz estan en el marco del CUBO de pseudo-reflectancia
(`salidas/cubos/<toma>_cubo.npy`, 2592x1944x4, bandas G, R, RE, NIR), que el
script 01 construye co-registrando G, R y RE contra NIR (ECC + homografia).
Por eso aqui el GNDVI se calcula con las bandas G y NIR DEL CUBO: la mascara
encaja pixel a pixel, sin ninguna homografia en el calculo.

Los TIFF crudos `_MS_G.TIF` / `_MS_NIR.TIF` NO sirven para esto, medido sobre
planta_03 M1: (1) G esta desplazada ~31 px respecto de NIR (dx -23, dy -20;
paralaje entre lentes a 2-3 m, ver CLAUDE.md), asi que la mascara no cae en
el mismo pixel en las dos bandas; (2) son DN sin restar el nivel de negro
(3200) ni normalizar ganancia/exposicion/irradiancia, que son distintas en
cada banda. Resultado: mediana GNDVI 0.147 con los TIFF contra 0.458 con el
cubo, que es el valor publicado del proyecto (`sam2/tablas/indices_maestro`).

La foto RGB se registra al marco MS (SIFT + RANSAC contra la banda G, copia
literal del 19) SOLO para el fondo de las figuras; no entra en ningun numero.

--------------------------------------------------------------------------
METODO
--------------------------------------------------------------------------
  Umbral_GNDVI_Base[planta] = mediana del GNDVI de los pixeles de mascara de
    la Mision 1 de ESA planta.
  Pixel danado = GNDVI < Umbral_GNDVI_Base de su planta.
  Nivel 1 -- Severidad Global = danados / pixeles validos de la mascara x 100.
  Nivel 2 -- 4 circulos S1-S4 en las coordenadas (y radio) del CSV del
    script 19; severidad local = danados / pixeles validos del circulo x 100,
    con el MISMO umbral de la planta.
  Pixeles validos = mascara == True y GNDVI finito (una banda saturada es NaN
  en el cubo; G y NIR casi nunca saturan, <0.02 %).

--------------------------------------------------------------------------
LIMITACIONES -- leer antes de citar un numero
--------------------------------------------------------------------------
  1. LA SEVERIDAD DE M1 ES ~50 % POR DEFINICION. Si el umbral es la mediana
     de M1, la mitad de los pixeles de M1 queda por debajo, este la planta
     sana o no. No mide dano absoluto: lo interpretable es el CAMBIO respecto
     a M1 (`N1_Cambio_vs_M1_pts`). Subir a 60 % en M3 significa que la
     distribucion de GNDVI se corrio hacia abajo, no que el 60 % de la hoja
     este enferma.
  2. La dispersion de GNDVI DENTRO de una foto (SD ~0.11) es tan grande como
     todo el rango entre plantas (CLAUDE.md, estadistica avanzada): cerca del
     umbral, la clase de un pixel es sensible a ruido.
  3. Entre misiones cambia la iluminacion (difusa en M1, mas directa en M2-M3)
     y no hay panel de calibracion. Con la mascara SAM2, el 40 % de la
     varianza de GNDVI es de mision (CLAUDE.md, 14a ronda): un corrimiento
     de toda la planta entre M1 y M2 puede ser luz, no clorofila.
  4. `prod_sam2` mete ~2 % de fondo (maceta, tierra, lona). `--capa prod_exg`
     da ~0 % de fondo.
  5. Las submuestras las ubico el 19 dirigidas a SU dano por color HSV (y con
     su capa de mascara); no fueron elegidas por GNDVI.
  6. No reemplaza a GNDVI_mediana ni entra a ninguna conclusion del estudio.
  7. La Mision 4 (2026-08-04) se OMITE: solo tiene foto RGB (script 22), sin
     NIR no hay GNDVI. Las graficas quedan con 3 barras (M1-M3), aunque el CSV
     del 19 traiga filas de M4 (se ignoran).

--------------------------------------------------------------------------
ARQUITECTURA DE SALIDA (2026-09-28)
--------------------------------------------------------------------------
  * N CONSTANTE POR GRUPO (2026-10-01): toda mascara evaluada de un mismo grupo
    tiene EXACTAMENTE el mismo numero de pixeles validos (mascara y GNDVI
    finito), N = la mas chica DE ESE GRUPO (`n_objetivo_por_grupo()`; o
    `--n-pixeles`, comun a los dos). Antes era la mas chica de la corrida. Se logra por RAREFACCION (submuestreo
    uniforme sin reemplazo, ver `rarefaccionar()`), aplicada al preparar cada
    toma y ANTES del umbral y de las severidades: el umbral de M1 es la mediana
    de sus N pixeles, asi que "M1 = 50 % por definicion" se sigue cumpliendo.
  * GRUPOS: mascara_01-05 = "Nacional", mascara_06-08 = "CCN51". Cada salida
    (carpetas, CSV, graficas generales) va separada por grupo.
  * NOMENCLATURA: las carpetas de datos se siguen llamando `planta_XX`; todo lo
    que el script produce dice `mascara_XX`. Solo las busquedas en el CSV del 19
    y en indices_maestro (entradas) vuelven al nombre `planta_XX`.
  * La tabla combinada se llama `comparativo_severidad_gndvi_lineabase_mascaras.csv`.
  * CUARTEO aislado (2026-10-01): `tablas/<grupo>/evolucion_cuarteo_<grupo>.csv`
    (metadata + columnas de cuarteo) y `figuras/<grupo>/cuarteo/
    Evolucion_Cuarteo_mascara_XX.png` (Q1-Q4 por mision + promedio punteado).

Uso (desde `pipeline/`):
    python 21_severidad_gndvi_lineabase.py
    python 21_severidad_gndvi_lineabase.py --capa prod_exg
    python 21_severidad_gndvi_lineabase.py --n-pixeles 350000
"""
import argparse
import glob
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
from matplotlib.patches import Patch

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas  # solo para LEER donde estan las carpetas

# --------------------------------------------------------------------------
# CONFIGURACION
# --------------------------------------------------------------------------
CARPETA_NPZ = rutas.SALIDAS / "segmentacion" / "mascaras"     # entrada, solo lectura
CARPETA_SALIDA = rutas.SALIDAS / "severidad_gndvi_lineabase_m1"
CARPETA_MAPAS = CARPETA_SALIDA / "mapas"
CARPETA_SUBMUESTRAS = CARPETA_SALIDA / "submuestras"
CARPETA_CUARTEO = CARPETA_SALIDA / "submuestras_cuarteo"
CARPETA_TABLAS = CARPETA_SALIDA / "tablas"
CARPETA_FIGURAS = CARPETA_SALIDA / "figuras"
CSV_SCRIPT_19 = rutas.SALIDAS / "severidad_color" / "tablas" / "severidad_color_submuestras.csv"

CAPA_DEFAULT = "prod_sam2"
METODO_DE_CAPA = {"prod_sam2": "sam2", "prod_exg": "exg", "prod_espectral": "espectral"}
BANDAS_CUBO = ("G", "R", "RE", "NIR")          # orden del cubo (02_mascara_e_indices.BANDAS)
IG, INIR = BANDAS_CUBO.index("G"), BANDAS_CUBO.index("NIR")
N_SUBMUESTRAS = 4
CRITERIO_CLONADO = "Clonado_Script_19"

COLOR_SANO = (40, 170, 60)          # verde
COLOR_DANADO = (215, 48, 39)        # rojo
TONOS_MISION = ["#86b6ef", "#2a78d6", "#104281", "#0d366b"]   # rampa ordinal (tiempo)
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
REJILLA = "#e4e3df"

COL_UMBRAL = "Umbral_GNDVI_Base_Mediana_M1"
COL_GLOBAL = "N1_Severidad_Global_pct"   # la UNICA columna que grafican las figuras

# grupos biologicos por numero de mascara (diseno experimental, CLAUDE.md)
GRUPOS = OrderedDict([("Nacional", range(1, 6)), ("CCN51", range(6, 9))])
SEMILLA_RAREFACCION = 20260928      # + crc32 de la toma: reproducible y distinta por toma

ESCRITOS = OrderedDict()
LIMPIADOS = OrderedDict()
AUDITORIA = {"chequeos": 0, "tomas": 0, "submuestras": 0, "cuarteos": 0, "barras": 0, "rarefacciones": 0}


# ==========================================================================
# NOMENCLATURA Y GRUPOS
# ==========================================================================
def id_mascara(planta):
    """'planta_03' (carpeta de datos) -> 'mascara_03' (todo lo que se produce)."""
    if not planta.startswith("planta_"):
        raise ValueError(f"carpeta de datos inesperada: {planta}")
    return "mascara_" + planta[len("planta_"):]


def toma_datos(toma):
    """'mascara_03_2026-07-06' -> 'planta_03_2026-07-06': solo para buscar en las entradas."""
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
def rarefaccionar(validos, n_objetivo, toma):
    """
    Sub-mascara con EXACTAMENTE `n_objetivo` pixeles, elegidos al azar, SIN
    reemplazo y con la misma probabilidad (N / A) entre los A pixeles validos.
    Semilla fija por toma: la corrida es reproducible.

    POR QUE RAREFACCION Y NO REDIMENSIONAR EL CUBO:
      - Redimensionar (bilineal/bicubico) inventa pixeles mezcla en cada borde
        de hoja y de lesion: reflectancias que no son ni hoja ni fondo, cuyo
        GNDVI cae del lado equivocado del umbral. Vecino mas cercano no las
        inventa, pero duplica o descarta pixeles de forma no uniforme (aliasing).
      - Un reescalado nunca da un area EXACTA: habria que completar erosionando
        o dilatando el borde, o sea cambiar la forma de la hoja.
      - Moveria el marco del cubo y los circulos S1-S4 del script 19 dejarian
        de caer en el mismo tejido.
    La rarefaccion (el estandar en ecologia para comparar muestras a igual
    esfuerzo de muestreo) no crea, modifica ni desplaza ningun pixel ni ningun
    valor de GNDVI: solo decide cuales cuentan. Como cada pixel entra con la
    misma probabilidad, cada hoja y cada lesion aporta en proporcion a su area
    (la topologia se conserva en esperanza), la severidad es un estimador
    INSESGADO de la de la mascara completa y su error (hipergeometrico) es
    < 0.08 pts con N ~4e5.
    """
    idx = np.flatnonzero(validos)
    if n_objetivo > idx.size:
        raise ValueError(f"{toma}: se piden {n_objetivo:,} px y hay {idx.size:,} validos; "
                         "no se inventan pixeles")
    rng = np.random.default_rng(SEMILLA_RAREFACCION + zlib.crc32(toma.encode()))
    elegidos = rng.choice(idx, size=n_objetivo, replace=False)
    out = np.zeros(validos.size, bool)
    out[elegidos] = True
    out = out.reshape(validos.shape)
    verificar(int(np.count_nonzero(out)) == n_objetivo and not (out & ~validos).any(),
              f"{toma}: la rarefaccion no dio {n_objetivo} px dentro de la mascara valida")
    AUDITORIA["rarefacciones"] += 1
    return out


def n_objetivo_por_grupo(completos, grupo_toma, n_manual=None):
    """
    N de rarefaccion INDEPENDIENTE por grupo biologico (2026-10-01): la mascara valida
    mas chica de CADA grupo, no la de toda la corrida. Antes las Nacional bajaban al N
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
            sys.exit(f"--n-pixeles {n:,} supera la mascara valida mas chica del grupo {grupo} "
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
    """Vacia mapas/, submuestras/, submuestras_cuarteo/, tablas/ y figuras/ de severidad_gndvi_lineabase_m1/."""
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
    """[(planta, visita, jpg, banda_g, npz, cubo)] con todo lo necesario presente."""
    tomas, sin_nir = [], []
    for carpeta_planta in sorted(rutas.DATOS.glob("planta_*")):
        for carpeta_visita in sorted(carpeta_planta.glob("visita_*")):
            planta = carpeta_planta.name
            visita = carpeta_visita.name.replace("visita_", "")
            jpgs = sorted(glob.glob(str(carpeta_visita / "*_D.JPG")))
            gs = sorted(glob.glob(str(carpeta_visita / "*_MS_G.TIF")))
            # toma SOLO RGB (Mision 4, script 22): sin NIR no hay GNDVI; se ignora
            # antes de cualquier otra comprobacion y no entra a la numeracion M1..Mn
            if not glob.glob(str(carpeta_visita / "*_MS_NIR.TIF")):
                sin_nir.append(f"{planta}_{visita}")
                continue
            npz = CARPETA_NPZ / f"{planta}_{visita}_mascaras.npz"
            cubo = rutas.CUBOS / f"{planta}_{visita}_cubo.npy"
            faltan = [n for n, ok in [("foto RGB", jpgs), ("banda G", gs), (npz.name, npz.exists()),
                                      (cubo.name, cubo.exists())] if not ok]
            if faltan:
                print(f"  [aviso] {planta}_{visita}: falta {', '.join(faltan)}; se omite")
                continue
            tomas.append((planta, visita, Path(jpgs[0]), Path(gs[0]), npz, cubo))
    if sin_nir:
        print("[AVISO] Misión 4 omitida: No contiene banda NIR para GNDVI")
        print(f"        ({len(sin_nir)} tomas solo RGB: {', '.join(sin_nir)})")
    return tomas


# ==========================================================================
# GNDVI -- sobre el cubo, en el mismo marco que la mascara
# ==========================================================================
def gndvi_de_cubo(ruta_cubo, forma_mascara):
    """GNDVI = (NIR - G) / (NIR + G) con las bandas co-registradas del cubo."""
    cubo = np.load(ruta_cubo, mmap_mode="r")
    if cubo.shape[:2] != tuple(forma_mascara):
        raise ValueError(f"cubo {cubo.shape[:2]} y mascara {tuple(forma_mascara)} no coinciden")
    g = np.asarray(cubo[..., IG], np.float64)
    nir = np.asarray(cubo[..., INIR], np.float64)
    den = nir + g
    with np.errstate(divide="ignore", invalid="ignore"):
        gndvi = np.where(den != 0, (nir - g) / den, np.nan)
    return gndvi


# ==========================================================================
# GEOMETRIA -- SOLO para el fondo de las figuras (copia literal del script 19)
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


def fondo_rgb(jpg, banda_g, forma):
    """RGB en el marco MS solo para dibujar; si el registro falla, fondo gris."""
    try:
        rgb = np.array(Image.open(jpg).convert("RGB"))
        H, inliers = registrar_rgb_a_ms(rgb, tifffile.imread(str(banda_g)))
        return rgb_al_marco_ms(rgb, H, forma), inliers
    except RuntimeError as e:
        print(f"    [aviso] registro RGB para el fondo fallo ({e}); fondo gris")
        return np.full((*forma, 3), 90, np.uint8), 0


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


def auditar_global(validos, danado, gndvi, umbral, n_dan, n_tot, sev):
    verificar(not (danado & ~validos).any(), "hay pixeles danados fuera de la mascara valida")
    verificar(np.array_equal(danado[validos], gndvi[validos] < umbral),
              "la clase de algun pixel no corresponde a GNDVI < umbral")
    verificar(n_tot == int(np.count_nonzero(validos)), "total != pixeles validos de la mascara")
    verificar(n_dan == int(np.count_nonzero(danado)), "conteo de danados inconsistente")
    verificar(sev == 100.0 * np.count_nonzero(danado) / np.count_nonzero(validos),
              "severidad global no reproducible")


def auditar_local(validos, danado, circulo, n_dan, n_tot, sev_k):
    verificar(n_tot == int(np.count_nonzero(validos & circulo)), "total local inconsistente")
    verificar(n_dan == int(np.count_nonzero(danado & validos & circulo)),
              "danados locales inconsistentes")
    verificar(0 <= n_dan <= n_tot <= int(np.count_nonzero(circulo)), "conteos locales fuera de rango")
    verificar(sev_k == 100.0 * n_dan / n_tot, "severidad local no reproducible")


def auditar_barras(barras, filas):
    for barra, (_, f) in zip(barras, filas.iterrows()):
        desde_px = round(100 * f["N1_Pixeles_Danados"] / f["N1_Pixeles_Totales"], 2)
        verificar(barra.get_height() == f[COL_GLOBAL] == desde_px,
                  f"barra de {f['Toma']} = {barra.get_height()} no es la severidad global")
        AUDITORIA["barras"] += 1
    verificar(len(barras) == len(filas), "numero de barras distinto al de tomas")


# ==========================================================================
# SUBMUESTRAS ANCLADAS AL SCRIPT 19
# ==========================================================================
def disco(forma, cx, cy, radio):
    yy, xx = np.ogrid[:forma[0], :forma[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radio ** 2


def cargar_coordenadas_19():
    """{toma: (centros [(cx, cy)] o None, radio, capa_19)} del CSV del script 19."""
    if not CSV_SCRIPT_19.exists():
        sys.exit(f"No existe {CSV_SCRIPT_19}: correr primero el script 19 "
                 "(el nivel 2 del 21 usa sus coordenadas)")
    d19 = pd.read_csv(CSV_SCRIPT_19, encoding="utf-8-sig")
    columnas = [f"S{k}_Centro_{e}_px" for k in range(1, N_SUBMUESTRAS + 1) for e in "XY"]
    faltan = [c for c in columnas + ["Radio_Submuestra_px"] if c not in d19.columns]
    if faltan:
        sys.exit(f"El CSV del 19 no tiene las columnas {faltan}")
    coords = {}
    for _, f in d19.iterrows():
        radio = None if pd.isna(f["Radio_Submuestra_px"]) else int(f["Radio_Submuestra_px"])
        centros = None if (f[columnas].isna().any() or radio is None) else \
            [(int(f[f"S{k}_Centro_X_px"]), int(f[f"S{k}_Centro_Y_px"]))
             for k in range(1, N_SUBMUESTRAS + 1)]
        coords[f["Toma"]] = (centros, radio, f["Capa_Mascara_npz"])
    return coords


# ==========================================================================
# FIGURAS POR TOMA
# ==========================================================================
def superponer(rgb, validos, danado, alfa=0.55):
    """Fondo atenuado; dentro de la mascara valida, verde = sano y rojo = danado."""
    out = rgb.astype(np.float32)
    out[~validos] *= 0.30
    sano = validos & ~danado
    for m, color in ((sano, COLOR_SANO), (danado, COLOR_DANADO)):
        out[m] = (1 - alfa) * out[m] + alfa * np.array(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def lineas_calculo(umbral, n_dan, n_tot, sev):
    return [f"Línea Base GNDVI (Mediana M1): {umbral:.4f}",
            f"Píxeles Dañados (GNDVI < Base): {n_dan:,} | Totales: {n_tot:,}",
            f"Severidad: {sev:.2f}%"]


def recuadro(ax, lineas, fontsize):
    """
    Datos del calculo FUERA de la imagen, debajo del eje (solo presentacion).
    Si el eje tiene leyenda, el recuadro se ancla debajo de ella para no pisarla.
    """
    kw = dict(ha="left", va="top", fontsize=fontsize, color="white", family="DejaVu Sans Mono",
              linespacing=1.4, annotation_clip=False,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="black", alpha=0.85, lw=0))
    ley = ax.get_legend()
    if ley is None:
        ax.annotate("\n".join(lineas), xy=(0, -0.015), xycoords="axes fraction",
                    xytext=(4, -6), textcoords="offset points", **kw)
    else:
        ax.annotate("\n".join(lineas), xy=(0, 0), xycoords=ley,
                    xytext=(4, -10), textcoords="offset points", **kw)


def leyenda(ax, n_sano, n_dan, umbral):
    tot = max(n_sano + n_dan, 1)
    ax.legend(handles=[
        Patch(facecolor=np.array(COLOR_SANO) / 255,
              label=f"Sano (GNDVI ≥ {umbral:.4f}): {100 * n_sano / tot:.2f} %"),
        Patch(facecolor=np.array(COLOR_DANADO) / 255,
              label=f"Dañado (GNDVI < {umbral:.4f}): {100 * n_dan / tot:.2f} %")],
        # FUERA de la imagen, debajo del eje: nunca tapa la planta
        loc="upper left", bbox_to_anchor=(0, -0.015), borderaxespad=0, fontsize=8.5, framealpha=0.9)


def figura_mascara(toma, mision, grupo, rgb_ms, validos, danado, gndvi, umbral, centros, radio,
                   n_dan, n_tot, sev, mediana_toma, n_completo, ruta):
    ys, xs = np.nonzero(validos)
    y0, y1 = max(0, ys.min() - 60), min(validos.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(validos.shape[1], xs.max() + 61)
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.6))
    axs[0].imshow(rgb_ms[y0:y1, x0:x1])
    axs[0].set_title("Color real (RGB registrado, solo fondo visual)", fontsize=10, color=TINTA)

    g = np.where(validos, gndvi, np.nan)[y0:y1, x0:x1]
    im = axs[1].imshow(g, cmap="Greens", vmin=0.2, vmax=0.8, interpolation="nearest")
    axs[1].set_facecolor("#1a1a1a")
    axs[1].set_title(f"GNDVI dentro de la máscara (mediana de esta toma {mediana_toma:.4f})",
                     fontsize=10, color=TINTA)
    fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.01).set_label("GNDVI", fontsize=9)

    axs[2].imshow(superponer(rgb_ms, validos, danado)[y0:y1, x0:x1], interpolation="nearest")
    axs[2].set_title("Sano / dañado respecto a la mediana de M1 de esta máscara\n"
                     f"{n_tot:,} px evaluados = rarefacción uniforme de {n_completo:,} "
                     f"({100 * n_tot / n_completo:.1f} %)\n"
                     "círculos: submuestras en las coordenadas del script 19",
                     fontsize=10, color=TINTA)
    for k, (cx, cy) in enumerate(centros, 1):
        axs[2].add_patch(plt.Circle((cx - x0, cy - y0), radio, edgecolor="white",
                                    facecolor="none", linewidth=2.0))
        axs[2].text(cx - x0, cy - y0 - radio - 6, f"S{k}", color="white", fontsize=10,
                    ha="center", va="bottom", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, lw=0))
    leyenda(axs[2], n_tot - n_dan, n_dan, umbral)
    recuadro(axs[2], lineas_calculo(umbral, n_dan, n_tot, sev)
             + [f"= {n_dan:,} / {n_tot:,} × 100"], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{toma} ({mision}, grupo {grupo})  |  "
                 + "  |  ".join(lineas_calculo(umbral, n_dan, n_tot, sev)),
                 fontsize=10.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    guardar_fig(fig, ruta, dpi=115, ajustar=True)


def figura_submuestra(toma, k, rgb_ms, validos, danado, gndvi, umbral, cx, cy, radio,
                      n_dan, n_tot, n_circ, sev, ruta):
    forma = validos.shape
    y0, y1 = max(0, cy - radio), min(forma[0], cy + radio + 1)
    x0, x1 = max(0, cx - radio), min(forma[1], cx + radio + 1)
    zona = disco(forma, cx, cy, radio)[y0:y1, x0:x1]
    v = validos[y0:y1, x0:x1] & zona
    real = rgb_ms[y0:y1, x0:x1].astype(np.float32)
    real[~zona] *= 0.25
    clases = superponer(rgb_ms[y0:y1, x0:x1], v, danado[y0:y1, x0:x1] & v, alfa=1.0)
    clases[~zona] = (clases[~zona] * 0.35).astype(np.uint8)
    med_local = float(np.median(gndvi[y0:y1, x0:x1][v])) if v.any() else float("nan")

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.8))
    axs[0].imshow(real.clip(0, 255).astype(np.uint8), interpolation="nearest")
    axs[0].set_title("Color real", fontsize=10, color=TINTA)
    axs[1].imshow(clases, interpolation="nearest")
    axs[1].set_title(f"Sano / dañado (mediana GNDVI del círculo {med_local:.4f})",
                     fontsize=10, color=TINTA)
    leyenda(axs[1], n_tot - n_dan, n_dan, umbral)
    recuadro(axs[0], lineas_calculo(umbral, n_dan, n_tot, sev), fontsize=8.5)
    recuadro(axs[1], [f"= {n_dan:,} / {n_tot:,} × 100",
                      f"círculo {n_circ:,} px; {n_circ - n_tot:,} fuera",
                      "de la máscara evaluada, excluidos"], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{toma} -- S{k} [{CRITERIO_CLONADO}] | centro ({cx}, {cy}), radio {radio} px\n"
                 + " | ".join(lineas_calculo(umbral, n_dan, n_tot, sev)), fontsize=9.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    guardar_fig(fig, ruta, dpi=110, ajustar=True)


# ==========================================================================
# PROCESO DE UNA TOMA
# ==========================================================================
def cargar_toma(npz, cubo, capa):
    """(validos, gndvi, pixeles_mascara, pixeles_sin_gndvi): mascara .npz sobre el cubo."""
    print(f"    Cargando máscara estricta capa: {capa}  ({npz.name}) sobre {cubo.name}")
    capas = cargar_npz(npz)
    if capa not in capas:
        raise KeyError(f"capa '{capa}' no esta en {npz.name} (hay: {sorted(capas)})")
    mascara = capas[capa]
    gndvi = gndvi_de_cubo(cubo, mascara.shape)
    validos = mascara & np.isfinite(gndvi)
    if not validos.any():
        raise RuntimeError("mascara sin pixeles de GNDVI valido")
    return validos, gndvi, int(mascara.sum()), int(mascara.sum() - validos.sum())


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


def procesar_toma(mascara_id, visita, mision, jpg, banda_g, preparada, umbral, capa, coords_19,
                  n_objetivo):
    toma = f"{mascara_id}_{visita}"
    grupo = grupo_de(mascara_id)
    # validos YA rarefactados; n_completo / mediana_completa: la mascara valida entera
    validos, gndvi, n_mascara, sin_gndvi, n_completo, mediana_completa = preparada
    valores = gndvi[validos]

    # ---- NIVEL 1 ---------------------------------------------------------------
    danado = np.zeros_like(validos)
    danado[validos] = valores < umbral
    n_tot = int(validos.sum())
    verificar(n_tot == n_objetivo, f"{toma}: {n_tot} px evaluados, se esperaban {n_objetivo}")
    n_dan = int(danado.sum())
    sev = severidad(n_dan, n_tot)
    auditar_global(validos, danado, gndvi, umbral, n_dan, n_tot, sev)
    firma = (n_dan, n_tot, sev)
    mediana_toma = float(np.median(valores))
    print(f"    NIVEL 1: GNDVI mediana {mediana_toma:.4f} vs base {umbral:.4f} | "
          f"Píxeles Dañados: {n_dan:,} | Totales: {n_tot:,} | Severidad: {sev:.2f}%"
          f" | rarefaccion {n_tot:,}/{n_completo:,} px"
          + (f" | {sin_gndvi} px de mascara sin GNDVI (saturados) excluidos" if sin_gndvi else ""))

    fila = OrderedDict([
        ("Toma", toma), ("Mascara", mascara_id), ("Grupo", grupo), ("Mision", mision),
        ("Visita", visita),
        ("Es_Linea_Base", mision == "M1"), ("Capa_Mascara_npz", capa),
        ("Fuente_GNDVI", "cubo co-registrado (salidas/cubos)"),
        (COL_UMBRAL, round(umbral, 6)),
        ("N1_GNDVI_Mediana_Toma", round(mediana_toma, 6)),
        ("N1_GNDVI_Media_Toma", round(float(valores.mean()), 6)),
        ("N1_GNDVI_p25_Toma", round(float(np.percentile(valores, 25)), 6)),
        ("N1_GNDVI_p75_Toma", round(float(np.percentile(valores, 75)), 6)),
        ("N1_GNDVI_Mediana_Mascara_Completa", round(mediana_completa, 6)),
        ("N1_Pixeles_Mascara", n_mascara), ("N1_Pixeles_Sin_GNDVI_Excluidos", sin_gndvi),
        ("N1_Pixeles_Validos_Completos", n_completo),
        ("N1_Fraccion_Rarefaccion", round(n_tot / n_completo, 6)),
        ("N1_Pixeles_Totales", n_tot), ("N1_Pixeles_Danados", n_dan),
        ("N1_Pixeles_Sanos", n_tot - n_dan),
        (COL_GLOBAL, round(sev, 2)),
    ])

    # ---- NIVEL 2 ---------------------------------------------------------------
    centros, radio, capa_19 = coords_19.get(toma_datos(toma), (None, None, None))
    fila["N2_Origen_Coordenadas"] = CSV_SCRIPT_19.name
    fila["N2_Capa_Mascara_Script_19"] = capa_19
    fila["N2_Radio_Submuestra_px"] = radio
    campos = ("Criterio_Ubicacion", "Centro_X_px", "Centro_Y_px", "Pixeles_Circulo_Geometrico",
              "Pixeles_Totales_Local", "Pixeles_Danados_Local", "GNDVI_Mediana_Local",
              "Severidad_Local_pct")
    if centros is None:
        print(f"    [ADVERTENCIA] {toma}: sin coordenadas validas en el CSV del script 19; "
              "se omiten las submuestras, solo Nivel 1")
        for k in range(1, N_SUBMUESTRAS + 1):
            for campo in campos:
                fila[f"N2_S{k}_{campo}"] = np.nan
        centros = []

    rgb_ms, inliers = fondo_rgb(jpg, banda_g, validos.shape)
    fila["Inliers_Registro_RGB_Solo_Visual"] = inliers
    carpeta_sub = CARPETA_SUBMUESTRAS / grupo / mascara_id
    carpeta_sub.mkdir(parents=True, exist_ok=True)
    textos = []
    for k, (cx, cy) in enumerate(centros, 1):
        circulo = disco(validos.shape, cx, cy, radio)
        d = circulo & validos
        n_tot_k = int(d.sum())
        n_dan_k = int((danado & d).sum())
        fila[f"N2_S{k}_Criterio_Ubicacion"] = CRITERIO_CLONADO
        fila[f"N2_S{k}_Centro_X_px"] = cx
        fila[f"N2_S{k}_Centro_Y_px"] = cy
        fila[f"N2_S{k}_Pixeles_Circulo_Geometrico"] = int(circulo.sum())
        fila[f"N2_S{k}_Pixeles_Totales_Local"] = n_tot_k
        fila[f"N2_S{k}_Pixeles_Danados_Local"] = n_dan_k
        if n_tot_k == 0:
            print(f"    [ADVERTENCIA] {toma} S{k}: el circulo no contiene pixeles validos de "
                  f"mascara evaluada (capa '{capa}'); severidad local = NaN")
            fila[f"N2_S{k}_GNDVI_Mediana_Local"] = np.nan
            fila[f"N2_S{k}_Severidad_Local_pct"] = np.nan
            textos.append(f"S{k} sin mascara")
            continue
        sev_k = severidad(n_dan_k, n_tot_k)
        auditar_local(validos, danado, circulo, n_dan_k, n_tot_k, sev_k)
        AUDITORIA["submuestras"] += 1
        fila[f"N2_S{k}_GNDVI_Mediana_Local"] = round(float(np.median(gndvi[d])), 6)
        fila[f"N2_S{k}_Severidad_Local_pct"] = round(sev_k, 2)
        textos.append(f"S{k} {n_dan_k:,}/{n_tot_k:,}={sev_k:.1f}%")
        figura_submuestra(toma, k, rgb_ms, validos, danado, gndvi, umbral, cx, cy, radio,
                          n_dan_k, n_tot_k, int(circulo.sum()), sev_k,
                          carpeta_sub / f"{toma}_S{k}.png")
    if centros:
        print(f"    NIVEL 2 (anclado al 19, radio {radio}): " + " | ".join(textos))

    verificar((int(danado.sum()), int(validos.sum()),
               severidad(int(danado.sum()), int(validos.sum()))) == firma,
              "el calculo de submuestras altero la severidad global")

    # ---- CUARTEO: 4 cuadrantes alrededor del centroide (se AGREGA; no toca N1 ni N2) ---
    cuarteo_toma = cuarteo(validos, danado)
    fila.update(columnas_cuarteo(*cuarteo_toma))
    print(f"    CUARTEO (centro {cuarteo_toma[0]:.1f},{cuarteo_toma[1]:.1f}): "
          + texto_cuarteo(*cuarteo_toma[2:]))
    verificar((int(danado.sum()), int(validos.sum()),
               severidad(int(danado.sum()), int(validos.sum()))) == firma,
              "el cuarteo altero la severidad global")
    AUDITORIA["tomas"] += 1

    carpeta_mapa = CARPETA_MAPAS / grupo / mascara_id
    carpeta_mapa.mkdir(parents=True, exist_ok=True)
    figura_mascara(toma, mision, grupo, rgb_ms, validos, danado, gndvi, umbral, centros,
                   radio or 0, n_dan, n_tot, sev, mediana_toma, n_completo,
                   carpeta_mapa / f"{toma}_mapa_severidad_gndvi.png")
    (CARPETA_CUARTEO / grupo).mkdir(parents=True, exist_ok=True)
    figura_submuestra_cuarteo(toma, mision, grupo, superponer(rgb_ms, validos, danado), validos,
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


def grafica_general(df, misiones, grupo):
    """Grafica general EXCLUSIVA de un grupo (Nacional o CCN51)."""
    d = df[df.Grupo == grupo]
    mascaras = sorted(d["Mascara"].unique(), key=clave_taxonomica)
    verificar(all(grupo_de(m) == grupo for m in mascaras), f"mascara ajena en la grafica {grupo}")
    n_px = int(d["N1_Pixeles_Totales"].iloc[0])
    ancho = 0.8 / len(misiones)
    x = np.arange(len(mascaras))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.55 * len(mascaras) + 2.5), 5.2))
    for j, (mision, visita) in enumerate(misiones.items()):
        filas = [d[(d.Mascara == m) & (d.Mision == mision)] for m in mascaras]
        verificar(all(len(f) <= 1 for f in filas), "toma duplicada en la tabla")
        if not any(len(f) for f in filas):
            continue
        sub = pd.concat([f for f in filas if len(f)])
        pos = [x[i] + (j - (len(misiones) - 1) / 2) * ancho for i, f in enumerate(filas) if len(f)]
        barras = ax.bar(pos, sub[COL_GLOBAL].to_numpy(), width=ancho * 0.92, color=TONOS_MISION[j],
                        label=f"{mision} ({visita})" + (" -- línea base" if j == 0 else ""),
                        zorder=2)
        auditar_barras(barras, sub)
        for b in barras:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7, color=TINTA_SECUNDARIA)
    ax.axhline(50, color=TINTA_SECUNDARIA, linewidth=0.9, linestyle="--", zorder=3)
    # valor fisico real detras del 50 %: el umbral GNDVI (mediana de su M1) de cada mascara
    for i, m in enumerate(mascaras):
        umbrales_m = d.loc[d.Mascara == m, COL_UMBRAL].unique()
        verificar(len(umbrales_m) == 1, f"{m}: umbral no unico en la grafica general")
        ax.text(x[i], 52.0, f"Umbral: {umbrales_m[0]:.4f}", ha="center", va="bottom", fontsize=8,
                color=TINTA_SECUNDARIA, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none",
                          alpha=0.85))
    ax.set_xticks(x)
    ax.set_xticklabels(mascaras, fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_ylabel("Severidad global (%)  = píxeles con GNDVI < mediana M1", fontsize=9.5,
                  color=TINTA_SECUNDARIA)
    ax.set_title(f"Severidad por GNDVI, grupo {grupo}\n"
                 f"umbral = mediana de la Misión 1 de cada "
                 f"máscara -- {n_px:,} px por máscara", fontsize=11, color=TINTA, loc="left")
    estilo_ejes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=len(misiones), loc="upper left")
    ax.set_ylim(0, max(d[COL_GLOBAL].max() * 1.25, 62))
    fig.text(0.01, 0.01, f"Máscara .npz: {d['Capa_Mascara_npz'].iloc[0]}, rarefactada a {n_px:,} px  |  "
             "línea discontinua: 50 % = M1 por definición\n"
             "GNDVI del cubo co-registrado  |  leer el cambio respecto a M1  |  exploratorio",
             fontsize=7.5, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / grupo / f"severidad_general_gndvi_lineabase_{grupo}.png",
                dpi=140)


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
    for xi, v, cambio, med in zip(x, vals, d["N1_Cambio_vs_M1_pts"], d["N1_GNDVI_Mediana_Toma"]):
        extra = "" if xi == 0 or pd.isna(cambio) else f" ({cambio:+.2f} pts)"
        ax.text(xi, v, f"{v:.2f} %{extra}\nGNDVI med. {med:.4f}", ha="center", va="bottom",
                fontsize=8.5, color=TINTA, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}\n{v}"
                        for m, v in zip(d["Mision"], d["Visita"])],
                       fontsize=9, color=TINTA_SECUNDARIA)
    ax.set_ylabel("Severidad global (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_ylim(0, max(vals.max() * 1.3, 1))
    # umbral de SU M1, leido de la fila de linea base; todas las filas deben llevar el mismo
    base = d[d["Es_Linea_Base"]]
    verificar(len(base) == 1, f"{mascara_id}: se esperaba exactamente una fila M1 de linea base")
    umbral = float(base[COL_UMBRAL].iloc[0])
    verificar(bool((d[COL_UMBRAL] == umbral).all()),
              f"{mascara_id}: filas con umbral distinto del de su M1")
    ax.set_title(f"Evolución de la severidad GNDVI -- {mascara_id} ({grupo})",
                 fontsize=10, color=TINTA, loc="left", pad=24)
    ax.text(0, 1.015, f"Umbral GNDVI (Mediana propia M1): {umbral:.4f}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9, color=TINTA, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.3", facecolor="#f4f3ef",
                      edgecolor=TINTA_SECUNDARIA, linewidth=0.6))
    estilo_ejes(ax)
    fig.text(0.01, 0.01, "línea discontinua = severidad de su M1 (~50 % por definición)  |  "
             f"{int(d['N1_Pixeles_Totales'].iloc[0]):,} px por toma (rarefacción)",
             fontsize=7.5, color=TINTA_SECUNDARIA)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    guardar_fig(fig, CARPETA_FIGURAS / grupo / f"Evolucion_GNDVI_M1_Base_{mascara_id}.png", dpi=140)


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
    Evolucion por mision de la severidad GNDVI de cada cuadrante (Q1-Q4) de UNA
    mascara, con el promedio de cuadrantes punteado. Lineas y no barras agrupadas:
    4 series x 3 misiones se leen mejor como trayectorias. Solo lee el DataFrame.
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
    ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}\n{v}\nprom. "
                        + ("NaN" if np.isnan(p) else f"{p:.1f} %")
                        for m, v, p in zip(d["Mision"], d["Visita"], prom)],
                       fontsize=9, color=TINTA_SECUNDARIA)
    vals = d[[f"{q}_Severidad_pct" for q in CUADRANTES]].to_numpy(dtype=float)
    ax.set_ylim(0, max(np.nanmax(vals) * 1.15, 1))
    ax.set_xlim(-0.3, len(d) - 0.7)
    ax.set_ylabel("Severidad GNDVI (%)", fontsize=10, color=TINTA_SECUNDARIA)
    ax.set_title(f"Evolución del cuarteo (GNDVI) -- {mascara_id} ({grupo})",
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
    y un segmento discontinuo con la severidad GNDVI GLOBAL de la hoja entera (N1,
    ponderada por pixel) de esa fecha. Complementa a grafica_evolucion_cuarteo() (lineas):
    aqui se compara mejor la magnitud de los cuadrantes dentro de UNA fecha. Solo lee el
    DataFrame.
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
        ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}\n{v}\nglobal {g:.1f} %"
                            for m, v, g in zip(d["Mision"], d["Visita"], glob)],
                           fontsize=9, color=TINTA_SECUNDARIA)
        tope = np.nanmax(np.r_[d[[f"{q}_Severidad_pct" for q in CUADRANTES]].to_numpy(dtype=float).ravel(),
                               glob])
        ax.set_ylim(0, max(tope * 1.15, 1))
        ax.set_ylabel("Severidad GNDVI (%)", fontsize=10, color=TINTA_SECUNDARIA)
        ax.set_title(f"Severidad GNDVI por cuadrante -- {mascara_id} ({grupo})",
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
    """Estadistica de la severidad global y del GNDVI por grupo y mision (unidad = mascara)."""
    r = (df.groupby(["Grupo", "Mision"])
         .agg(N_Mascaras=("Mascara", "nunique"),
              Pixeles_por_Mascara=("N1_Pixeles_Totales", "first"),
              Severidad_Media_pct=(COL_GLOBAL, "mean"),
              Severidad_Mediana_pct=(COL_GLOBAL, "median"),
              Severidad_SD_pct=(COL_GLOBAL, "std"),
              Severidad_Min_pct=(COL_GLOBAL, "min"),
              Severidad_Max_pct=(COL_GLOBAL, "max"),
              Cambio_vs_M1_Medio_pts=("N1_Cambio_vs_M1_pts", "mean"),
              Cambio_vs_M1_SD_pts=("N1_Cambio_vs_M1_pts", "std"),
              GNDVI_Mediana_Media=("N1_GNDVI_Mediana_Toma", "mean"),
              GNDVI_Mediana_SD=("N1_GNDVI_Mediana_Toma", "std"))
         .reset_index())
    r["Grupo"] = pd.Categorical(r["Grupo"], categories=list(GRUPOS), ordered=True)
    r = r.sort_values(["Grupo", "Mision"]).reset_index(drop=True)
    r["Grupo"] = r["Grupo"].astype(str)
    orden = [list(GRUPOS).index(g) for g in r["Grupo"]]
    verificar(orden == sorted(orden), "resumen por grupo fuera del orden Nacional -> CCN51")
    return r.round(4)


def auditar_coordenadas_19(df):
    d19 = pd.read_csv(CSV_SCRIPT_19, encoding="utf-8-sig").set_index("Toma")
    n = 0
    for _, f in df.iterrows():
        t19 = toma_datos(f["Toma"])
        if t19 not in d19.index or pd.isna(f.get("N2_S1_Centro_X_px")):
            continue
        g = d19.loc[t19]
        verificar(f["N2_Radio_Submuestra_px"] == g["Radio_Submuestra_px"],
                  f"{f['Toma']}: radio distinto al del script 19")
        for k in range(1, N_SUBMUESTRAS + 1):
            for e in "XY":
                verificar(f[f"N2_S{k}_Centro_{e}_px"] == g[f"S{k}_Centro_{e}_px"],
                          f"{f['Toma']} S{k}: coordenada {e} distinta a la del script 19")
            n += 1
    print(f"  [OK] Coordenadas IDENTICAS a las del script 19: {n} submuestras (centro X, Y y radio)")


def contrastar_con_indices_maestro(df, capa):
    """
    La mediana GNDVI por toma debe reproducir la tabla de produccion del mismo
    metodo. No es identica al bit: el pipeline usa (NIR - G) / (NIR + G + 1e-6)
    (`02_mascara_e_indices.calcular_indices`) y aqui se usa la formula exacta
    sin eps; con reflectancias del orden de 0.01 eso mueve la mediana ~5e-5.
    Tolerancia 1e-3, un orden por debajo de cualquier diferencia interpretable.
    """
    metodo = METODO_DE_CAPA.get(capa)
    ruta = rutas.SALIDAS / metodo / "tablas" / "indices_maestro.csv" if metodo else None
    if ruta is None or not ruta.exists():
        print(f"  [aviso] sin indices_maestro para la capa '{capa}'; no se contrasta")
        return
    im = pd.read_csv(ruta)
    im["Toma"] = im["planta"] + "_" + im["visita"].astype(str)
    m = df.merge(im[["Toma", "GNDVI_mediana", "n_pixeles_validos"]], on="Toma", how="left")
    dif = (m["N1_GNDVI_Mediana_Toma"] - m["GNDVI_mediana"]).abs()
    ok = int((dif < 1e-3).sum())
    print(f"  [OK] Mediana GNDVI por toma vs {ruta.relative_to(rutas.SALIDAS)}: {ok}/{len(m)} "
          f"tomas coinciden (dif. max {dif.max():.2e}; esperado por el eps=1e-6 del pipeline)"
          if ok == len(m) else
          f"  [aviso] Mediana GNDVI vs {ruta.relative_to(rutas.SALIDAS)}: solo {ok}/{len(m)} "
          f"coinciden (dif. max {dif.max():.4f}); revisar capa/mascara")


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # consola de Windows (cp1252) y acentos
    ap = argparse.ArgumentParser(
        description="Severidad por GNDVI con umbral = mediana de la Mision 1 de cada mascara, "
                    "N pixeles constante y salidas por grupo Nacional / CCN51.")
    ap.add_argument("--capa", default=CAPA_DEFAULT,
                    help=f"capa del .npz que define la mascara (default {CAPA_DEFAULT})")
    ap.add_argument("--n-pixeles", type=int, default=None,
                    help="pixeles por mascara tras la rarefaccion, comun a ambos grupos "
                         "(default: la mascara valida mas chica DE CADA grupo; no puede superarla)")
    args = ap.parse_args()

    limpiar_salidas_previas()
    coords_19 = cargar_coordenadas_19()
    print(f"\n  [OK] Submuestras ancladas al CSV del script 19: "
          f"{sum(c[0] is not None for c in coords_19.values())}/{len(coords_19)} tomas con S1-S4")
    tomas = listar_tomas()          # lee de las carpetas planta_XX
    if not tomas:
        sys.exit("No hay tomas con foto RGB + banda G + .npz + cubo")
    visitas = sorted({t[1] for t in tomas})
    misiones = OrderedDict((f"M{i}", v) for i, v in enumerate(visitas, 1))
    mision_de = {v: m for m, v in misiones.items()}
    print(f"  {len(tomas)} tomas | misiones: " + ", ".join(f"{m}={v}" for m, v in misiones.items()))
    print("  [OK] GNDVI = (NIR - G) / (NIR + G) sobre el CUBO co-registrado, en el mismo marco "
          "que la mascara .npz (sin homografia en el calculo)")

    # ---- PREPARACION: todas las tomas, luego N por grupo y rarefaccion ------------
    print("\n=== PREPARACION de las mascaras (mascara .npz sobre el cubo) ===")
    preparadas, por_mascara, grupo_toma = OrderedDict(), OrderedDict(), {}
    # orden de proceso ESTRICTO (Nacional 01-05 -> CCN51 06-08, luego visita), sin
    # depender del orden alfabetico del glob. La rarefaccion no depende del orden:
    # su semilla es fija + crc32 de la toma.
    tomas = sorted(tomas, key=lambda t: (clave_taxonomica(id_mascara(t[0])), t[1]))
    for planta, visita, jpg, g, npz, cubo in tomas:
        mascara_id = id_mascara(planta)
        toma = f"{mascara_id}_{visita}"
        print(f"  -- {toma} ({mision_de[visita]}, grupo {grupo_de(mascara_id)})")
        try:
            preparadas[toma] = cargar_toma(npz, cubo, args.capa)
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"    [ERROR] {e}; se omite la toma")
            continue
        grupo_toma[toma] = grupo_de(mascara_id)
        por_mascara.setdefault(mascara_id, []).append((visita, jpg, g))
    if not preparadas:
        sys.exit("No se pudo preparar ninguna toma")
    completos = {t: int(p[0].sum()) for t, p in preparadas.items()}
    print("\n=== ESCALAMIENTO: rarefaccion uniforme, N INDEPENDIENTE por grupo biologico ===")
    n_grupo = n_objetivo_por_grupo(completos, grupo_toma, args.n_pixeles)
    for toma, (validos, gndvi, n_mascara, sin_gndvi) in preparadas.items():
        mediana_completa = float(np.median(gndvi[validos]))
        preparadas[toma] = (rarefaccionar(validos, n_grupo[grupo_toma[toma]], toma), gndvi,
                            n_mascara, sin_gndvi, completos[toma], mediana_completa)

    umbrales, filas = OrderedDict(), []
    for mascara_id in sorted(por_mascara, key=clave_taxonomica):
        lista = sorted(por_mascara[mascara_id])            # por visita
        grupo = grupo_de(mascara_id)
        print(f"\n=== {mascara_id} ({grupo}) ===")
        toma_m1 = f"{mascara_id}_{misiones['M1']}"
        if toma_m1 not in preparadas:
            print(f"  [ADVERTENCIA] {mascara_id} sin toma valida de la Mision 1: sin umbral base, "
                  "se omite")
            continue
        validos_m1, gndvi_m1 = preparadas[toma_m1][:2]
        umbral = float(np.median(gndvi_m1[validos_m1]))
        umbrales[mascara_id] = umbral
        print(f"  Umbral_GNDVI_Base ({mascara_id}, mediana de su M1 {misiones['M1']}): {umbral:.4f}  "
              f"sobre {int(validos_m1.sum()):,} px (rarefactada)")
        for visita, jpg, g in lista:
            toma = f"{mascara_id}_{visita}"
            print(f"  -- {toma} ({mision_de[visita]})")
            try:
                filas.append(procesar_toma(mascara_id, visita, mision_de[visita], jpg, g,
                                           preparadas[toma], umbral, args.capa, coords_19,
                                           n_grupo[grupo]))
            except ErrorAuditoria:
                raise
            except (RuntimeError, KeyError, ValueError) as e:
                print(f"    [ERROR] {e}; se omite la toma")

    if not filas:
        sys.exit("No se proceso ninguna toma")
    df = ordenar_taxonomico(pd.DataFrame(filas), extra=("Visita",))
    ref = df[df.Es_Linea_Base].set_index("Mascara")[COL_GLOBAL]
    df.insert(df.columns.get_loc(COL_GLOBAL) + 1, "N1_Cambio_vs_M1_pts",
              (df[COL_GLOBAL] - df["Mascara"].map(ref)).round(2))
    ruta_csv = CARPETA_TABLAS / "comparativo_severidad_gndvi_lineabase_mascaras.csv"
    guardar_csv(df, ruta_csv)
    df = pd.read_csv(ruta_csv, encoding="utf-8-sig")   # se grafica lo que se entrega
    resumen = resumen_por_grupo(df)
    guardar_csv(resumen, CARPETA_TABLAS / "resumen_severidad_gndvi_por_grupo.csv")

    print("\n=== VERIFICACIONES ===")
    verificar(bool((df["N1_Pixeles_Totales"] == df["Grupo"].map(n_grupo)).all()),
              "alguna toma no se evaluo con el N de su grupo")
    print(f"  [OK] Las {len(df)} tomas se evaluaron con exactamente el N de su grupo: "
          + ", ".join(f"{g} {n:,} px" for g, n in n_grupo.items()))
    for _, f in df[df.Es_Linea_Base].iterrows():
        verificar(f[COL_GLOBAL] <= 50.0, f"{f['Toma']}: M1 con mas de 50 % bajo su propia mediana")
    print("  [OK] En M1 cada mascara queda <= 50 % bajo su mediana (esperado por definicion)")
    # el contraste con la tabla de produccion usa la mediana de la mascara COMPLETA
    # y el nombre de toma de las entradas (planta_XX), que es como esta indexada
    contrastar_con_indices_maestro(
        df.assign(Toma=df["Toma"].map(toma_datos),
                  N1_GNDVI_Mediana_Toma=df["N1_GNDVI_Mediana_Mascara_Completa"]), args.capa)
    dif_rar = (df["N1_GNDVI_Mediana_Toma"] - df["N1_GNDVI_Mediana_Mascara_Completa"]).abs()
    print(f"  [OK] Mediana GNDVI rarefactada vs mascara completa: dif. max {dif_rar.max():.2e} "
          f"(media {dif_rar.mean():.2e})")
    auditar_coordenadas_19(df)
    for grupo in GRUPOS:
        d = df[df.Grupo == grupo]
        if d.empty:
            print(f"  [aviso] grupo {grupo} sin tomas procesadas")
            continue
        (CARPETA_TABLAS / grupo).mkdir(parents=True, exist_ok=True)
        (CARPETA_FIGURAS / grupo).mkdir(parents=True, exist_ok=True)
        guardar_csv(d, CARPETA_TABLAS / grupo / f"comparativo_severidad_gndvi_lineabase_{grupo}.csv")
        guardar_csv(tabla_cuarteo(d), CARPETA_TABLAS / grupo / f"evolucion_cuarteo_{grupo}.csv")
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
    print("\nUmbral GNDVI (mediana de la Mision 1) de cada mascara:")
    for mascara_id in sorted(umbrales, key=clave_taxonomica):
        u = umbrales[mascara_id]
        print(f"  {mascara_id} ({grupo_de(mascara_id)}): {u:.4f}")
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
                   "Cambio_vs_M1_Medio_pts", "GNDVI_Mediana_Media"]].to_string(index=False))
    print(f"\n[OK] AUDITORIA MATEMATICA EXITOSA: {AUDITORIA['chequeos']:,} verificaciones, 0 fallos")
    print(f"  - Rarefaccion: {AUDITORIA['rarefacciones']} mascaras con EXACTAMENTE el N de su "
          "grupo (" + ", ".join(f"{g} {n:,} px" for g, n in n_grupo.items())
          + "), todos dentro de su mascara valida original")
    print(f"  - Nivel 1: {AUDITORIA['tomas']} tomas; danado == GNDVI < umbral de SU mascara, "
          "solo pixeles evaluados")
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
