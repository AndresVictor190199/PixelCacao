"""
12_evaluacion_mascaras.py
=========================
Compara MODELOS DE SEGMENTACION entre si, sin calcular ningun indice de
vegetacion. El objetivo es elegir la tecnica correcta antes de volver a
medir nada: si la mascara esta mal, todo indice calculado sobre ella
hereda el error, y ninguna estadistica posterior lo puede detectar.

LOS CUATRO CANDIDATOS
---------------------
    espectral   El metodo actual (script 02): triple criterio Otsu sobre
                NDVI, GNDVI y CI_RE en el cubo MS, mas apertura y filtro de
                tamano de region. Es la mascara con la que se calculo todo
                lo entregado hasta hoy.
    exg         Exceso de verde sobre la foto RGB, umbral de Otsu, y
                transferencia al marco MS por homografia (script 11).
    sam2        SAM 2 de Meta sobre el RGB con prompt de caja, misma
                transferencia.
    sam2_exg    Hibrido: SAM2 delimita DONDE esta la planta, ExG decide QUE
                pixel dentro de ella es hoja. La interseccion de ambos.

Por que el hibrido merece probarse: los dos metodos fallan por motivos
opuestos y complementarios. SAM2 rellena los huecos entre hojas (mete
maceta, tierra y sombra) pero acierta el limite exterior del objeto. ExG
acierta el borde de cada hoja pero no sabe nada de objetos, asi que
cualquier cosa verde fuera de la planta -- maleza en la lona, hoja de una
planta vecina que entra en el encuadre -- le pasa igual. La interseccion
recorta cada uno con la fortaleza del otro.

COMO SE MIDE SIN VERDAD DE CAMPO
--------------------------------
No hay mascaras anotadas a mano, asi que no se puede calcular una IoU
contra verdad. Lo que si se puede es construir una REFERENCIA DE COLOR
conservadora sobre el RGB, independiente de los cuatro metodos, y medir
contra ella. Calibrada sobre estas tomas (ver probe de HSV):

    FONDO_SEGURO  H 100-135, S > 50   -> lona azul. 60-67 % del encuadre.
                  El pico de tono cae en H 102-109 en las tres misiones,
                  o sea que la referencia no se mueve con la iluminacion.
    HOJA_SEGURA   H  25-90,  S > 50, V > 30 -> verde inequivoco. 6-10 %.
    AMBIGUO       el resto (~25 %): gris de maceta, reflejo especular
                  sobre la lona, sombra profunda. No se usa para juzgar.

De ahi salen dos numeros con significados distintos:

    contaminacion = % de la mascara que cae en FONDO_SEGURO.
        Es evidencia DURA. Un pixel de lona azul dentro de una mascara de
        hoja es un error, sin discusion posible.
    recobrado     = % de HOJA_SEGURA que la mascara captura.
        Es un limite INFERIOR de la cobertura real: la hoja en sombra
        profunda cae en AMBIGUO, asi que una mascara que la capture bien
        no recibe credito por ella. Sirve para comparar metodos entre si,
        no como porcentaje absoluto de hoja recuperada.

HONESTIDAD SOBRE EL SESGO: la referencia es de color, asi que favorece por
construccion a los metodos que tambien miran color (exg, y sam2 en menor
medida). Por eso NO se usa como veredicto unico. Se complementa con dos
medidas que no dependen de ella:

    estabilidad   coeficiente de variacion del area de la mascara para la
                  MISMA planta entre las 3 visitas. Las plantas crecen algo
                  en dos semanas, pero no cambian de tamano por un factor
                  de 2. Un CV alto delata una mascara que responde a la
                  iluminacion de la toma en vez de a la planta.
    IoU cruzada   cuanto se parecen los metodos entre si. No dice quien
                  tiene razon, si dice donde discrepan.

y, sobre todo, con la inspeccion visual sobre color real, que es la unica
prueba en la que un humano puede juzgar directamente que es hoja y que no.

TODAS LAS MASCARAS SE COMPARAN CRUDAS
-------------------------------------
Sin filtro de sombra, sin filtro de reflejo especular y sin erosion. Esos
filtros contestan una pregunta distinta ("cual pixel de hoja es USABLE
para radiometria") y aplicarlos aqui mezclaria las dos cosas. La mascara
espectral se invoca con pct_sombra=0 y pct_especular=100 para desactivarlos
y que la comparacion sea de segmentacion contra segmentacion.

Salidas en salidas/segmentacion/ (ver rutas.py):
    <planta>_<visita>_mascaras.npz   las 4 mascaras en el marco MS,
                                     empaquetadas con np.packbits
    evaluacion_mascaras.csv          una fila por toma y metodo
    iou_cruzada.csv                  matriz media de IoU entre metodos
"""

import glob
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import rutas

DATOS = rutas.DATOS
MODELOS = rutas.MODELOS

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
METODOS = ["espectral", "exg", "sam2", "sam2_exg"]


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


seg = _importar(BASE / "02_mascara_e_indices.py", "seg")
mr = _importar(BASE / "11_mascara_rgb.py", "mr")


# --------------------------------------------------------------------------
# REFERENCIA DE COLOR (independiente de los cuatro metodos)
# --------------------------------------------------------------------------

def referencia_color(rgb):
    """
    Clasifica cada pixel del RGB en fondo seguro / hoja segura / ambiguo.

    Los umbrales estan en HSV de OpenCV (H en 0-179, no 0-359) y salen de
    medir el histograma de tono sobre tomas de las tres misiones, no de un
    valor teorico. Ver la cabecera para los porcentajes observados.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    fondo = (H >= 100) & (H <= 135) & (S > 50)
    hoja = (H >= 25) & (H <= 90) & (S > 50) & (V > 30)
    return fondo, hoja


# --------------------------------------------------------------------------
# SAM2: la carga y el cacheo del predictor viven en 11_mascara_rgb.py
# (mr.predictor_sam2() / mr.segmentar_rgb_sam2()), compartidos con el resto
# del framework para no duplicar la logica de cacheo en dos scripts.
# --------------------------------------------------------------------------
# UNA TOMA: las cuatro mascaras en el marco MS + su referencia de color
# --------------------------------------------------------------------------

def evaluar_toma(planta, visita, guardar_npz=True):
    carpeta = DATOS / planta / f"visita_{visita}"
    nir = sorted(glob.glob(str(carpeta / "*_MS_NIR.TIF")))[0]
    prefijo = Path(nir).name.replace("_NIR.TIF", "")

    rgb = np.array(Image.open(sorted(glob.glob(str(carpeta / "*_D.JPG")))[0]).convert("RGB"))
    banda_g = tifffile.imread(str(carpeta / f"{prefijo}_G.TIF"))
    cubo = np.load(rutas.cubo(planta, visita))
    forma = cubo.shape[:2]

    H, n_inliers = mr.registrar_rgb_a_ms(rgb, banda_g)

    # -- segmentacion en el marco RGB
    m_exg_rgb = mr.segmentar_rgb_exg(rgb)
    m_sam_rgb, score = mr.segmentar_rgb_sam2(rgb)
    m_hib_rgb = m_sam_rgb & m_exg_rgb

    # -- todo al marco MS, que es donde se van a usar
    #
    # SE GUARDAN DOS JUEGOS, y la distincion importa (cambio de la 13a ronda):
    #
    #   CRUDAS  -- solo el segmentador, con sombra y especular desactivados.
    #              Era el criterio original para ELEGIR segmentador: aisla el
    #              algoritmo de los filtros de usabilidad.
    #   PRODUCCION -- lo que realmente entra al calculo de indices. Para ExG y
    #              SAM2 incluye relleno de huecos foliares, crecimiento por
    #              NIR, erosion y filtros de sombra/especular (11a y 12a
    #              ronda); para la espectral, sus filtros normales.
    #
    # Hasta la 12a ronda solo se guardaban las crudas, y por eso las figuras
    # de comparacion seguian mostrando una version del metodo ExG que ya no
    # era la que se usaba. Con las dos, se puede ver el segmentador aislado Y
    # el pipeline completo.
    mascaras = {
        "espectral": seg.mascara_hoja(cubo, pct_sombra=0, pct_especular=100),
        "exg": mr.transferir_mascara(m_exg_rgb, H, forma),
        "sam2": mr.transferir_mascara(m_sam_rgb, H, forma),
        "sam2_exg": mr.transferir_mascara(m_hib_rgb, H, forma),
    }
    produccion = {
        "espectral": seg.mascara_hoja(cubo),
        "exg": mr.mascara_desde_rgb(carpeta, prefijo, cubo, metodo="exg")[0],
        "sam2": mr.mascara_desde_rgb(carpeta, prefijo, cubo, metodo="sam2")[0],
    }

    # -- la referencia de color tambien al marco MS, para medir todo en el mismo sitio
    rgb_ms = cv2.warpPerspective(rgb, H, (forma[1], forma[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    fondo, hoja = referencia_color(rgb_ms)
    # fuera del campo de vision del RGB no hay informacion: no cuenta ni a favor ni en contra
    valido = rgb_ms.sum(2) > 0

    filas = []
    for etapa, juego in [("cruda", mascaras), ("produccion", produccion)]:
        for nombre, m in juego.items():
            m = m & valido
            n = int(m.sum())
            filas.append({
                "planta": planta, "visita": visita, "metodo": nombre,
                "etapa": etapa, "px": n,
                "pct_encuadre": 100 * m.mean(),
                "contaminacion": 100 * (m & fondo).sum() / max(n, 1),
                "pct_hoja_segura": 100 * (m & hoja).sum() / max(n, 1),
                "recobrado": 100 * (m & hoja).sum() / max(int(hoja.sum()), 1),
                "inliers": n_inliers, "score_sam": score,
            })

    if guardar_npz:
        np.savez_compressed(
            rutas.mascara_npz(planta, visita),
            forma=np.array(forma),
            **{k: np.packbits(v) for k, v in mascaras.items()},
            **{f"prod_{k}": np.packbits(v) for k, v in produccion.items()},
            ref_fondo=np.packbits(fondo), ref_hoja=np.packbits(hoja),
        )
    return pd.DataFrame(filas), {**mascaras, **{f"prod_{k}": v for k, v in produccion.items()}}, rgb_ms


def cargar_mascaras(planta, visita):
    """Relee un npz guardado y desempaqueta las mascaras a booleano."""
    z = np.load(rutas.mascara_npz(planta, visita))
    forma = tuple(z["forma"])
    n = forma[0] * forma[1]
    return {k: np.unpackbits(z[k])[:n].astype(bool).reshape(forma)
            for k in z.files if k != "forma"}


# --------------------------------------------------------------------------
# AGREGADOS
# --------------------------------------------------------------------------

def iou_cruzada(df_lista):
    """
    Media de la IoU entre cada par de metodos, sobre todas las tomas, en las
    DOS etapas.

    Las dos hacen falta y dicen cosas distintas:
      cruda      compara SEGMENTADORES entre si, con el post-proceso apagado.
                 Es la que sirvio para elegir metodo en la 5a ronda.
      produccion compara los PIPELINES completos -- lo que de verdad entra al
                 calculo de indices.

    Reportar solo la cruda daba una imagen desactualizada: con el relleno de
    huecos y el crecimiento por NIR (11a y 12a ronda) ExG y SAM2 pasan de
    IoU 0.737 (crudas) a 0.902 (produccion), o sea que casi convergen. Ese
    numero se estaba citando de memoria y no lo emitia ningun script.

    Devuelve un DataFrame largo: etapa, metodo_a, metodo_b, iou.
    """
    filas = []
    for etapa, pref in (("cruda", ""), ("produccion", "prod_")):
        acum = {}
        for mascaras in df_lista:
            for a in METODOS:
                for b in METODOS:
                    ka, kb = pref + a, pref + b
                    if ka not in mascaras or kb not in mascaras:
                        continue
                    i = np.logical_and(mascaras[ka], mascaras[kb]).sum()
                    u = np.logical_or(mascaras[ka], mascaras[kb]).sum()
                    acum.setdefault((a, b), []).append(i / max(u, 1))
        for (a, b), v in acum.items():
            filas.append({"etapa": etapa, "metodo_a": a, "metodo_b": b,
                          "iou": float(np.mean(v))})
    return pd.DataFrame(filas)


def estabilidad(df):
    """CV del area de la mascara entre las 3 visitas de la misma planta."""
    g = df.groupby(["metodo", "planta"])["px"]
    cv = (g.std() / g.mean()).groupby("metodo").mean() * 100
    return cv.rename("cv_area_pct")


if __name__ == "__main__":
    solo = sys.argv[1:] or None       # p.ej.: python 12_...py planta_08 planta_01
    print("=" * 72)
    print("Evaluacion de modelos de segmentacion  (solo mascaras, sin indices)")
    print("=" * 72)

    filas, guardadas, t0 = [], [], time.time()
    for planta in PLANTAS:
        if solo and planta not in solo:
            continue
        for visita in VISITAS:
            try:
                df, mascaras, _ = evaluar_toma(planta, visita)
            except Exception as e:
                print(f"  {planta} {visita}: ERROR -> {e}", flush=True)
                continue
            filas.append(df)
            guardadas.append(mascaras)
            r = df[df.etapa == "produccion"].set_index("metodo")
            print(f"  {planta} {visita}  inliers={int(r.inliers.iloc[0]):3d}  "
                  + "  ".join(f"{m}: {r.loc[m,'pct_encuadre']:4.1f}% "
                              f"(lona {r.loc[m,'contaminacion']:5.2f}%)"
                              for m in r.index), flush=True)

    df = pd.concat(filas, ignore_index=True)
    df.to_csv(rutas.segmentacion("tablas") / "evaluacion_mascaras.csv", index=False)

    M = iou_cruzada(guardadas)
    M.to_csv(rutas.segmentacion("tablas") / "iou_cruzada.csv", index=False)

    n_tomas = df[["planta", "visita"]].drop_duplicates().shape[0]
    print(f"\n{n_tomas} tomas en {time.time()-t0:.0f} s")
    for etapa in ("cruda", "produccion"):
        sub = df[df.etapa == etapa]
        if sub.empty:
            continue
        print(f"\n--- resumen, mascaras {etapa.upper()} (media de las tomas) ---")
        res = sub.groupby("metodo")[["pct_encuadre", "contaminacion",
                                     "pct_hoja_segura", "recobrado"]].mean()
        res = res.join(estabilidad(sub))
        print(res.round(2).to_string())
    for etapa in ("cruda", "produccion"):
        sub = M[M.etapa == etapa]
        if sub.empty:
            continue
        print(f"\n--- IoU cruzada entre metodos ({etapa}) ---")
        print(sub.pivot(index="metodo_a", columns="metodo_b", values="iou")
              .round(3).to_string())
