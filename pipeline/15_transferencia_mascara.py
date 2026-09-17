"""
15_transferencia_mascara.py
===========================
Visualiza y audita el paso que lleva la mascara del marco RGB al marco
multiespectral -- el eslabon del que depende TODO el analisis con mascara
"exg" o "sam2", y que hasta ahora solo estaba descrito en texto.

QUE TRANSFORMACION SE APLICA, EXACTAMENTE
-----------------------------------------
NO es un desplazamiento de pixeles para compensar la separacion entre
lentes. Es una HOMOGRAFIA completa (8 grados de libertad) estimada con
SIFT + RANSAC sobre el contenido de cada par de imagenes:

    [x_rgb]       [ h00 h01 h02 ] [x_ms]
    [y_rgb]  ~    [ h10 h11 h12 ] [y_ms]
    [  1  ]       [ h20 h21  1  ] [  1 ]

Medido en estas tomas, la matriz contiene:
    escala      1.52 - 2.05   <- el componente DOMINANTE, no un shift
    rotacion    -2.8 a +2.5 grados
    traslacion  129 - 500 px
    perspectiva ~2e-5 (pequena pero no nula)

El componente dominante es la ESCALA, no la traslacion, porque los dos
sensores no estan solo desplazados: tienen campos de vision DISTINTOS. El
marco MS (2592x1944) cubre aprox. el 84 % del ancho del RGB (5280x3956).
Un desplazamiento puro nunca podria alinearlos.

POR QUE SE ESTIMA POR IMAGEN Y NO SE FIJA UNA VEZ
-------------------------------------------------
Se podria pensar que basta medir la geometria una vez (son los mismos dos
lentes en todas las tomas). No alcanza, y la razon esta en la escena: una
homografia describe exactamente el mapeo de UN plano. Aqui hay dos
profundidades distintas -- la lona al fondo y las hojas 10-30 cm mas cerca
de la camara -- y con dos sensores separados unos 3 cm hay paralaje entre
ellas. La homografia que ajusta RANSAC es un compromiso que depende de
sobre que plano cayeron los puntos SIFT de esa toma.

Eso explica que la escala ajustada varie entre tomas (1.52 a 2.05) cuando
la optica es fija: en la Mision 3 la lona tiene mas textura aprovechable
(295 inliers de media contra 46 en la Mision 2), asi que los puntos caen
mas sobre el fondo y la homografia se ajusta al plano de la lona.

CONSECUENCIA PRACTICA, y es la limitacion honesta de este paso: la mascara
transferida es exacta sobre el plano donde cayeron los puntos, y arrastra
un error residual de pocos pixeles sobre los objetos a otra profundidad.
Por eso `mascara_desde_rgb()` erosiona el borde 7 px antes de usarla: no es
un capricho, es el margen que absorbe ese residuo.

Salidas (en salidas/segmentacion/):
    figuras/<metodo>/fig_transferencia_mascara.png  el recorrido completo
    figuras/<metodo>/fig_cruda_vs_produccion.png    intermedia vs. la usada
    figuras/<metodo>/fig_bandas_<planta>.png        UNA POR PLANTA: sus 3
                                            misiones sobre las 4 bandas + RGB
    tablas/<metodo>/calidad_registro.csv    control por toma de las 24
    tablas/<metodo>/contraste_por_banda.csv contraste dentro/fuera por banda

Figuras y tablas van a una SUBCARPETA POR SEGMENTADOR (13a ronda): todas
dependen de que mascara se use, y sin separarlas era facil mirar una de
SAM2 creyendo que era de ExG -- peor aun, correr este script con `sam2`
sobreescribia en silencio los CSV de `exg`, porque compartian nombre. Las
que COMPARAN metodos entre si (script 13 y 14) se quedan en `figuras/` y
`tablas/` a secas, porque no pertenecen a ninguno.
"""

import glob
import importlib.util
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _importar(BASE / "11_mascara_rgb.py", "mr")
seg = _importar(BASE / "02_mascara_e_indices.py", "seg")

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]

C_MASCARA = "#ff2fa6"     # magenta: visible sobre lona azul y sobre hoja verde
C_MARCO = "#ffd400"       # amarillo: el cuadrilatero del marco MS sobre el RGB
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2,
    "font.size": 9, "figure.dpi": 130,
})


def descomponer(H):
    """
    Separa la homografia en sus componentes interpretables.

    La submatriz 2x2 superior izquierda lleva escala y rotacion; la tercera
    columna, la traslacion; la tercera FILA, la perspectiva (0 en una
    transformacion afin pura).
    """
    A = H[:2, :2]
    return {
        "escala_x": float(np.hypot(A[0, 0], A[1, 0])),
        "escala_y": float(np.hypot(A[0, 1], A[1, 1])),
        "rotacion_deg": float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
        "traslacion_x": float(H[0, 2]),
        "traslacion_y": float(H[1, 2]),
        "perspectiva": float(np.hypot(H[2, 0], H[2, 1])),
    }


def _n8(x):
    """Normaliza una banda a 0-255 recortando colas, para poder dibujarla."""
    lo, hi = np.nanpercentile(x, [2, 98])
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


def _ventana_con_mas_borde(mascara, lado=340):
    """
    Encuentra el recorte con mas borde de mascara, que es donde se puede
    juzgar la alineacion: en el centro de una hoja cualquier corrimiento es
    invisible, en el borde se ve de inmediato.
    """
    k = np.ones((3, 3), np.uint8)
    borde = cv2.morphologyEx(mascara.astype(np.uint8), cv2.MORPH_GRADIENT, k)
    integral = cv2.integral(borde.astype(np.float32))
    h, w = mascara.shape
    mejor, pos = -1, (h // 2, w // 2)
    for y in range(0, h - lado, lado // 2):
        for x in range(0, w - lado, lado // 2):
            s = (integral[y + lado, x + lado] - integral[y, x + lado]
                 - integral[y + lado, x] + integral[y, x])
            if s > mejor:
                mejor, pos = s, (y, x)
    y, x = pos
    return slice(y, y + lado), slice(x, x + lado)


def cargar_toma(planta, visita, metodo="exg"):
    """
    Todo lo necesario para dibujar el recorrido de una toma.

    Devuelve DOS mascaras en el marco MS, y la distincion importa:
      m_cruda -- solo transferencia geometrica. Es un paso INTERMEDIO.
      m_prod  -- la que realmente se usa para calcular indices: la cruda
                 mas erosion de 7 px, filtro de sombra (percentil 15 de
                 NIR) y filtro de reflejo especular.

    Medido sobre las 24 tomas, la diferencia entre las dos es enorme y por
    eso hay que dibujar la de produccion: la cruda arrastra 14.6 % de
    pixeles que NO son hoja (segun Otsu sobre NIR), la de produccion 0.7 %,
    con 18 de 24 tomas exactamente en 0.0 %. El filtro de sombra elimina
    justo los pixeles oscuros que el desalineamiento residual mete.
    """
    carpeta = rutas.DATOS / planta / f"visita_{visita}"
    rgb = np.array(Image.open(sorted(glob.glob(str(carpeta / "*_D.JPG")))[0]).convert("RGB"))
    pref = Path(sorted(glob.glob(str(carpeta / "*_MS_NIR.TIF")))[0]).name.replace("_NIR.TIF", "")
    banda_g = tifffile.imread(str(carpeta / f"{pref}_G.TIF"))
    cubo = np.load(rutas.cubo(planta, visita))

    H, inliers = mr.registrar_rgb_a_ms(rgb, banda_g)
    m_rgb = (mr.segmentar_rgb_exg(rgb) if metodo == "exg"
             else mr.segmentar_rgb_sam2(rgb)[0])
    m_cruda = mr.transferir_mascara(m_rgb, H, cubo.shape[:2])
    m_prod, _ = mr.mascara_desde_rgb(carpeta, pref, cubo, metodo=metodo)
    return rgb, cubo, H, inliers, m_rgb, m_cruda, m_prod


def figura(casos, metodo="exg"):
    fig, axes = plt.subplots(len(casos), 4, figsize=(18.5, 4.6 * len(casos)))
    axes = np.atleast_2d(axes)

    for r, (planta, visita) in enumerate(casos):
        rgb, cubo, H, inliers, m_rgb, m_cruda, m_ms = cargar_toma(planta, visita, metodo)
        d = descomponer(H)
        nir = _n8(cubo[..., seg.IDX["NIR"]])

        # -- 1. RGB nativo, con la mascara y con el marco MS proyectado
        s = (slice(None, None, 4), slice(None, None, 4))
        ax = axes[r, 0]
        ax.imshow(rgb[s])
        ov = np.zeros((*m_rgb[s].shape, 4))
        ov[m_rgb[s]] = [*matplotlib.colors.to_rgb(C_MASCARA), 0.42]
        ax.imshow(ov)
        esq = np.float32([[0, 0], [cubo.shape[1], 0],
                          [cubo.shape[1], cubo.shape[0]], [0, cubo.shape[0]]]).reshape(-1, 1, 2)
        proy = cv2.perspectiveTransform(esq, H).reshape(-1, 2) / 4
        ax.plot(*np.append(proy, proy[:1], axis=0).T, color=C_MARCO, lw=2.4)
        ax.set_title(f"{planta} · {visita}\n① máscara sobre el RGB nativo (5280×3956)\n"
                     f"amarillo = dónde cae el marco MS", fontsize=9, loc="left")

        # -- 2. el destino: banda NIR del cubo MS, sin mascara
        ax = axes[r, 1]
        ax.imshow(nir, cmap="gray")
        ax.set_title(f"② destino: cubo MS (2592×1944), banda NIR\n"
                     f"registro: {inliers} inliers · escala {d['escala_x']:.2f}×{d['escala_y']:.2f} · "
                     f"rot {d['rotacion_deg']:+.1f}°", fontsize=9, loc="left")

        # -- 3. la mascara ya transferida, encima del NIR
        ax = axes[r, 2]
        ax.imshow(nir, cmap="gray")
        ov = np.zeros((*m_ms.shape, 4))
        ov[m_ms] = [*matplotlib.colors.to_rgb(C_MASCARA), 0.40]
        ax.imshow(ov)
        cont, _ = cv2.findContours(m_ms.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for c in cont:
            c = c.reshape(-1, 2)
            if len(c) > 2:
                ax.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]),
                        color=C_MASCARA, lw=1.0)
        # OJO: este panel dibuja la mascara de PRODUCCION, no la transferida a
        # secas. Etiquetarlo mal fue lo que llevo a un diagnostico equivocado
        # en la 10a ronda -- el paso intermedio arrastra 14.6 % de no-hoja que
        # los filtros posteriores eliminan.
        ax.set_title(f"③ máscara FINAL de producción — {100*m_ms.mean():.1f}% del encuadre\n"
                     f"transferida + huecos foliares + crecimiento NIR\n"
                     f"+ erosión 7 px + sombra adaptativa + especular",
                     fontsize=9, loc="left")

        # -- 4. zoom al borde: la prueba de si el registro es bueno
        rec = _ventana_con_mas_borde(m_ms)
        ax = axes[r, 3]
        ax.imshow(nir[rec], cmap="gray")
        for c in cont:
            c = c.reshape(-1, 2)
            cc = c - np.array([rec[1].start, rec[0].start])
            dentro = ((cc[:, 0] >= 0) & (cc[:, 0] < rec[1].stop - rec[1].start) &
                      (cc[:, 1] >= 0) & (cc[:, 1] < rec[0].stop - rec[0].start))
            if dentro.sum() > 2:
                ax.plot(cc[dentro, 0], cc[dentro, 1], ".", color=C_MASCARA, ms=1.6)
        ax.set_title("④ zoom al borde — ¿el contorno cae sobre\nel borde real de la hoja en NIR?",
                     fontsize=9, loc="left")

        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    fig.suptitle("Cómo viaja la máscara del RGB al cubo multiespectral  ·  "
                 f"segmentador: {metodo}", fontsize=13, y=0.995, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    salida = rutas.segmentacion("figuras", metodo) / "fig_transferencia_mascara.png"
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida}")


def figura_cruda_vs_produccion(casos, metodo="exg"):
    """
    Contrasta el paso intermedio contra la mascara real, sobre NIR.

    Existe porque la primera version de este script dibujaba la mascara
    CRUDA y eso llevo a un diagnostico equivocado: se veia fondo oscuro
    dentro del contorno y parecia contaminacion del resultado. No lo es --
    esos pixeles los quita el filtro de sombra despues. Medido: 14.6 % de
    no-hoja en la cruda contra 0.7 % en la de produccion.
    """
    fig, axes = plt.subplots(len(casos), 3, figsize=(14.5, 4.5 * len(casos)))
    axes = np.atleast_2d(axes)
    for r, (planta, visita) in enumerate(casos):
        _, cubo, _, _, _, m_cruda, m_prod = cargar_toma(planta, visita, metodo)
        nirf = cubo[..., seg.IDX["NIR"]]
        nir = _n8(nirf)
        from skimage.filters import threshold_otsu
        es_hoja = np.nan_to_num(nirf, nan=0) > threshold_otsu(nirf[np.isfinite(nirf)])
        rec = _ventana_con_mas_borde(m_prod, lado=420)

        for c, (m, etq) in enumerate([(m_cruda, "① CRUDA (solo transferencia)"),
                                      (m_prod, "② PRODUCCIÓN (la que se usa)")]):
            ax = axes[r, c]
            ax.imshow(nir[rec], cmap="gray")
            ov = np.zeros((*m[rec].shape, 4))
            ov[m[rec]] = [*matplotlib.colors.to_rgb(C_MASCARA), 0.45]
            ax.imshow(ov)
            nh = 100 * (m & ~es_hoja).sum() / max(m.sum(), 1)
            ax.set_title(f"{planta} · {visita}\n{etq}\nno-hoja dentro: {nh:.1f}%",
                         fontsize=9, loc="left")

        # que quitaron exactamente los filtros
        ax = axes[r, 2]
        ax.imshow(nir[rec], cmap="gray")
        quitado = (m_cruda & ~m_prod)[rec]
        ov = np.zeros((*quitado.shape, 4))
        ov[quitado] = [1, 0.27, 0, 0.6]
        ax.imshow(ov)
        ax.set_title("③ lo que quitan erosión + sombra + especular\n"
                     "(naranja: cae sobre fondo oscuro, no sobre hoja)",
                     fontsize=9, loc="left")
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    fig.suptitle("Máscara intermedia vs. máscara de producción, sobre NIR",
                 fontsize=12.5, y=0.995, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    salida = rutas.segmentacion("figuras", metodo) / "fig_cruda_vs_produccion.png"
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida}")


def figura_bandas_por_planta(planta, metodo="exg"):
    """
    UNA FIGURA POR PLANTA: sus 3 misiones sobre RGB + las 4 bandas MS.

    Por que una por planta y no las 24 juntas (decision de la 13a ronda, a
    pedido de Victor): con 24 filas x 5 columnas cada panel queda demasiado
    chico para juzgar si el contorno cae sobre el borde de la hoja, que es
    justo lo que hay que poder ver. Por planta son 3 filas y cada panel
    conserva resolucion util.

    Por que mirar las CUATRO bandas y no solo NIR: la mascara se calcula una
    vez y se aplica a las cuatro, pero esas bandas se co-registraron entre si
    con ECC en el script 01, y ese registro salio flojo para G y R
    (correlacion 0.34-0.43, bajo el umbral 0.5 que el propio script marca).
    Si el desalineamiento fuera grave, la mascara caeria bien sobre NIR y mal
    sobre G/R, y todos los indices que mezclan bandas heredarian el error.

    Cada panel lleva sus metricas: % del encuadre, lona incorporada,
    recobrado del verde inequivoco, pureza, y el contraste dentro/fuera de
    esa banda.
    """
    bandas = ["G", "R", "RE", "NIR"]
    fig, axes = plt.subplots(len(VISITAS), 5, figsize=(20.5, 4.4 * len(VISITAS)))
    axes = np.atleast_2d(axes)

    for r, visita in enumerate(VISITAS):
        rgb, cubo, H, inliers, _, _, m = cargar_toma(planta, visita, metodo)
        rgb_ms = cv2.warpPerspective(rgb, H, (cubo.shape[1], cubo.shape[0]),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
        Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        verde = (Hh >= 25) & (Hh <= 90) & (S > 50) & (V > 30)
        lona = (Hh >= 100) & (Hh <= 135) & (S > 50)
        maceta = ((S < 50) & (V < 110)) | ((Hh < 25) & (S > 50))
        n = max(int(m.sum()), 1)
        nv = max(int(verde.sum()), 1)
        s = (slice(None, None, 2), slice(None, None, 2))

        axes[r, 0].imshow(rgb_ms[s])
        ov = np.zeros((*m[s].shape, 4))
        ov[m[s]] = [*matplotlib.colors.to_rgb(C_MASCARA), 0.35]
        axes[r, 0].imshow(ov)
        axes[r, 0].set_title(
            f"{planta} · M{r+1} ({visita})  —  RGB registrado\n"
            f"{100*m.mean():.1f}% del marco · {int(m.sum()):,} px · {inliers} inliers\n"
            f"lona {100*(m & lona).sum()/n:.2f}% · maceta {100*(m & maceta).sum()/n:.2f}% · "
            f"recobra {100*(m & verde).sum()/nv:.0f}% · pureza {100*(m & verde).sum()/n:.0f}%",
            fontsize=8.5, loc="left")

        for c, banda in enumerate(bandas, start=1):
            b = cubo[..., seg.IDX[banda]]
            dentro, fuera = np.nanmedian(b[m]), np.nanmedian(b[~m])
            contraste = (dentro - fuera) / (dentro + fuera + 1e-12)
            nan_dentro = 100 * np.isnan(b)[m].sum() / n
            ax = axes[r, c]
            ax.imshow(_n8(b)[s], cmap="gray")
            ov = np.zeros((*m[s].shape, 4))
            ov[m[s]] = [*matplotlib.colors.to_rgb(C_MASCARA), 0.32]
            ax.imshow(ov)
            ax.set_title(f"banda {banda}\ncontraste dentro/fuera: {contraste:+.3f}\n"
                         f"saturado dentro de la máscara: {nan_dentro:.1f}%",
                         fontsize=8.5, loc="left")
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    fig.suptitle(
        f"{planta} — la misma máscara sobre las 4 bandas multiespectrales  ·  "
        f"segmentador: {metodo}\n"
        "contraste positivo en las cuatro porque la lona es AZUL y el sensor no tiene "
        "banda azul.  R es el más débil: ahí se ve la clorofila absorbiendo rojo.\n"
        "«saturado» es el Problema B — la banda RE satura en la mayoría de los píxeles de hoja",
        fontsize=12, y=0.999, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    salida = rutas.segmentacion("figuras", metodo) / f"fig_bandas_{planta}.png"
    fig.savefig(salida, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


def contraste_por_banda(metodo="exg"):
    """Contraste dentro/fuera de la mascara en cada banda, las 24 tomas."""
    filas = []
    for planta in PLANTAS:
        for visita in VISITAS:
            try:
                _, cubo, _, _, _, _, m = cargar_toma(planta, visita, metodo)
            except Exception:
                continue
            fila = {"planta": planta, "visita": visita}
            for banda in ["G", "R", "RE", "NIR"]:
                b = cubo[..., seg.IDX[banda]]
                d, f = np.nanmedian(b[m]), np.nanmedian(b[~m])
                fila[f"contraste_{banda}"] = (d - f) / (d + f + 1e-12)
            filas.append(fila)
    df = pd.DataFrame(filas)
    df.to_csv(rutas.segmentacion("tablas", metodo) / "contraste_por_banda.csv",
              index=False)
    return df


def auditar_las_24(metodo="exg"):
    """
    Control de calidad del registro en las 24 tomas.

    Cada fila mide, para una toma: la geometria del registro, el balance
    entre la mascara cruda y la de produccion, y el contraste que consigue.

    SOBRE LA REFERENCIA DE HOJA, y esto importa: se usa el VERDE INEQUIVOCO
    del RGB (HSV H 25-90, S>50, V>30) llevado al marco MS, la misma
    referencia validada en la quinta ronda. NO se usa "NIR > Otsu", que
    parece la opcion natural pero esta contaminada: en la Mision 1 el umbral
    de Otsu sobre NIR clasifica como hoja el 37-56 % del encuadre cuando el
    verde real es 8-18 % -- mete la lona, porque con luz difusa la lona
    tambien es brillante en NIR y el histograma no queda bimodal. En M2/M3
    la razon es ~1.0 y ahi si serviria. Se descarto por no ser fiable en
    las tres misiones por igual.

    `separacion_ndvi` = NDVI mediano dentro de la mascara menos fuera. NO es
    una medida limpia de calidad de registro por si sola: tambien depende
    del contraste intrinseco hoja-lona de esa mision, que en la Mision 1 es
    casi nulo (NDVI lona 0.697 vs hoja 0.715, ver CLAUDE.md). Sirve como
    deteccion de fallos gruesos -- si una toma diera separacion ~0 o
    negativa, la mascara estaria cayendo en el lugar equivocado.
    """
    filas = []
    for planta in PLANTAS:
        for visita in VISITAS:
            try:
                rgb, cubo, H, inliers, m_rgb, m_cruda, m_ms = cargar_toma(planta, visita, metodo)
            except Exception as e:
                print(f"  {planta} {visita}: ERROR -> {e}")
                continue
            ndvi = seg.calcular_indices(cubo)["NDVI"]

            # referencia de color en el marco MS
            rgb_ms = cv2.warpPerspective(rgb, H, (cubo.shape[1], cubo.shape[0]),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
            Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            verde = (Hh >= 25) & (Hh <= 90) & (S > 50) & (V > 30)
            lona = (Hh >= 100) & (Hh <= 135) & (S > 50)

            fila = {"planta": planta, "visita": visita, "inliers": inliers,
                    "pct_encuadre_cruda": 100 * m_cruda.mean(),
                    "pct_encuadre_prod": 100 * m_ms.mean()}
            fila.update(descomponer(H))
            # que conservan los filtros, que recobran, que contaminan
            fila["conserva_de_cruda_pct"] = 100 * m_ms.sum() / max(m_cruda.sum(), 1)
            fila["recobra_verde_pct"] = 100 * (m_ms & verde).sum() / max(verde.sum(), 1)
            fila["lona_dentro_pct"] = 100 * (m_ms & lona).sum() / max(m_ms.sum(), 1)
            fila["lona_dentro_cruda_pct"] = 100 * (m_cruda & lona).sum() / max(m_cruda.sum(), 1)
            fila["ndvi_dentro"] = float(np.nanmedian(ndvi[m_ms]))
            fila["ndvi_fuera"] = float(np.nanmedian(ndvi[~m_ms]))
            fila["separacion_ndvi"] = fila["ndvi_dentro"] - fila["ndvi_fuera"]
            filas.append(fila)
            print(f"  {planta} {visita}: inliers={inliers:>3}  escala={fila['escala_x']:.2f}  "
                  f"conserva={fila['conserva_de_cruda_pct']:.0f}%  "
                  f"recobra_verde={fila['recobra_verde_pct']:.0f}%  "
                  f"lona={fila['lona_dentro_pct']:.2f}%")
    df = pd.DataFrame(filas)
    ruta = rutas.segmentacion("tablas", metodo) / "calidad_registro.csv"
    df.to_csv(ruta, index=False)
    print(f"\n{ruta}  ({len(df)} filas)")
    return df


if __name__ == "__main__":
    metodo = sys.argv[1] if len(sys.argv) > 1 else "exg"
    print(f"Transferencia de mascara RGB -> MS  (segmentador: {metodo})\n")

    # una toma por mision: hace visible que la escala ajustada cambia
    casos = [("planta_03", "2026-07-06"), ("planta_03", "2026-07-14"),
             ("planta_03", "2026-07-20")]
    figura(casos, metodo)
    figura_cruda_vs_produccion(casos, metodo)

    print("\nUna figura de bandas por planta...")
    for planta in PLANTAS:
        figura_bandas_por_planta(planta, metodo)

    # contraste dentro/fuera por banda: hasta la 14a ronda esta tabla se
    # generaba a mano y no la emitia el __main__, asi que existia para exg y
    # no para sam2. Todo archivo de salidas/ tiene que ser regenerable.
    print("\nContraste por banda...")
    print(contraste_por_banda(metodo)
          [["contraste_G", "contraste_R", "contraste_RE", "contraste_NIR"]]
          .mean().round(3).to_string())

    print("\nAuditando las 24 tomas...")
    df = auditar_las_24(metodo)
    df["mision"] = df.visita.map({v: i + 1 for i, v in enumerate(VISITAS)})
    print("\n--- por mision ---")
    print(df.groupby("mision")[["inliers", "escala_x", "conserva_de_cruda_pct",
                                "recobra_verde_pct", "lona_dentro_cruda_pct",
                                "lona_dentro_pct"]].mean().round(2).to_string())
    print("\n  lona_dentro_cruda_pct -> lona_dentro_pct es lo que aportan los "
          "filtros de\n  erosion + sombra + especular sobre la mascara ya transferida.")
