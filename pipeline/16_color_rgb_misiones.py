"""
16_color_rgb_misiones.py
========================
Comparativa colorimetrica de las 8 plantas en las CUATRO misiones, usando
UNICAMENTE la foto RGB.

POR QUE EXISTE
--------------
El analisis de indices de vegetacion (scripts 01-15) cubre 3 misiones, no 4:
el 2026-08-04 solo se guardaron en la SD las fotos RGB, sin las 4 bandas
multiespectrales, asi que no hay cubo y no se puede calcular GNDVI ni CI_RE
para esa fecha. La Mision 4 quedo fuera de todo el estudio cuantitativo.

Pero al revisar las fotos RGB se encontro que **la decoloracion mas fuerte de
todo el experimento ocurre justamente entre la Mision 3 (07-20) y la Mision 4
(08-04)** -- una ventana de 15 dias que el estudio nunca midio. Varias plantas
pasan de dosel verde a 40-60 % de hoja seca/necrotica. Es decir: el veredicto
"no se detecta relacion clorofila-cadmio" describe una ventana de 2 semanas en
la que las plantas todavia estaban verdes, no el arco completo del experimento.

Este script cierra ese hueco con lo unico que existe para las 4 fechas: color
visible. No reemplaza a GNDVI (no hay NIR, no hay reflectancia calibrada), pero
permite dos cosas que antes no se podian hacer:

  1. Cuantificar la decoloracion M1->M4 planta por planta, con la Mision 4
     incluida.
  2. Contrastar la colorimetria RGB contra GNDVI en M1-M3, donde ambos existen.
     Si el color visible tampoco se mueve en M1-M3, entonces el rango angosto
     de GNDVI (0.44-0.55) no es un defecto del indice: es que en esa ventana
     las plantas de verdad seguian verdes.

IDENTIFICACION DE PLANTA EN LA MISION 4
---------------------------------------
La Mision 4 no esta en `datos/` (no tiene bandas MS), solo en `datos_crudos/`,
y sus fotos no estan etiquetadas por planta. La convencion de campo es
**numero de piedras sobre el palito = numero de planta**, visible en la esquina
inferior izquierda del encuadre. Se decodifico foto por foto:

    DJI_..._0002_D.JPG  1 piedra   -> planta_01
    DJI_..._0003_D.JPG  2 piedras  -> planta_02
    ...
    DJI_..._0009_D.JPG  8 piedras  -> planta_08

o sea, secuencial. El mapeo queda hard-codeado en MISION_4 y verificado
visualmente; si alguien reprocesa esa carpeta, revisar los recortes antes de
confiar en el orden.

POR QUE NO SE USA ExG PARA SEGMENTAR AQUI
------------------------------------------
ExG = (2G-R-B)/(R+G+B) mide EXCESO DE VERDE. Una hoja seca de color canela
tiene ExG bajo o negativo, asi que ExG la dejaria FUERA de la mascara --
justo el pixel que este analisis quiere medir. Usar ExG aqui sesgaria el
resultado hacia "no pasa nada": la planta perderia area de mascara en vez de
cambiar de color, y el porcentaje de verde dentro de la mascara se mantendria
alto por construccion.

Se usa en su lugar una mascara de FOLLAJE por tono (HSV) que acepta verde Y
senescente, y excluye el resto de la escena por sus propios colores:

    lona azul    H 100-135          -> fuera (queda fuera del rango de follaje)
    piso/maceta  S < 40 (grisaceo)  -> fuera
    tierra       V < 55 (muy oscura)-> fuera
    follaje      H 5-95, S>=40, V>=55 -> DENTRO (verde, amarillo y cafe claro)

El palito y las piedras del marcador caen en el rango de tono del follaje seco,
por eso se descarta la franja inferior del encuadre (donde siempre estan) y se
aplica un area minima por region conectada.

METRICAS
--------
Dentro de la mascara de follaje, cada pixel se clasifica por tono:
    verde       H 35-95   clorofila presente
    amarillo    H 22-35   clorosis / senescencia temprana
    cafe        H  5-22   necrosis / hoja seca

    pct_verde        % del follaje que sigue verde   <- la metrica principal
    pct_senescente   % amarillo + cafe
    area_follaje_pct % del encuadre ocupado por follaje (capta caida de hoja)
    gli_medio        Green Leaf Index sobre el follaje, continuo
    hue_medio        tono medio del follaje

CAVEAT DE ILUMINACION, declarado
--------------------------------
Las 4 misiones tienen iluminacion muy distinta (documentado en CLAUDE.md). El
TONO (H) es la componente de HSV mas robusta a eso -- un cambio de brillo mueve
V, no H -- por eso las metricas principales son proporciones por tono y no
valores absolutos de brillo. `gli_medio` si es sensible a iluminacion y se
reporta como apoyo, no como evidencia principal.
"""

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS_MS = ["2026-07-06", "2026-07-14", "2026-07-20"]

DOSIS = {"planta_01": 0.0, "planta_02": 0.5, "planta_03": 1.0, "planta_04": 1.5,
         "planta_05": 3.0, "planta_06": 0.0, "planta_07": 1.5, "planta_08": 3.0}
VARIEDAD = {p: ("Nacional" if int(p[-2:]) <= 5 else "CCN51") for p in PLANTAS}

# Mision 4: carpeta cruda + mapeo decodificado del marcador de piedras.
M4_DIR = rutas.DATOS_CRUDOS / "Mision4_040822026" / "DJI_202608041126_001"
MISION_4 = {
    "planta_01": "DJI_20260804113231_0002_D.JPG",   # 1 piedra
    "planta_02": "DJI_20260804113614_0003_D.JPG",   # 2 piedras
    "planta_03": "DJI_20260804113906_0004_D.JPG",   # 3 piedras
    "planta_04": "DJI_20260804114137_0005_D.JPG",   # 4 piedras
    "planta_05": "DJI_20260804114346_0006_D.JPG",   # 5 piedras
    "planta_06": "DJI_20260804114433_0007_D.JPG",   # 6 piedras
    "planta_07": "DJI_20260804114610_0008_D.JPG",   # 7 piedras
    "planta_08": "DJI_20260804114739_0009_D.JPG",   # 8 piedras
}
FECHA_M4 = "2026-08-04"

# --- umbrales de tono (OpenCV: H 0-179, S 0-255, V 0-255) ---
H_FOLLAJE = (5, 95)      # de cafe claro a verde; excluye la lona (100-135)
S_MIN, V_MIN = 40, 55    # descarta gris (piso, maceta) y oscuro (tierra, sombra)
H_VERDE = (35, 95)
H_AMARILLO = (22, 35)
H_CAFE = (5, 22)

RECORTE_INFERIOR = 0.12  # franja de abajo donde vive el marcador de piedras
AREA_MIN = 3000


# --------------------------------------------------------------------------
# ENTRADA
# --------------------------------------------------------------------------

def ruta_rgb(planta, mision):
    """Foto RGB de una toma. La Mision 4 sale de datos_crudos/, no de datos/."""
    if mision == 4:
        return M4_DIR / MISION_4[planta]
    carpeta = rutas.DATOS / planta / f"visita_{VISITAS_MS[mision - 1]}"
    jpgs = sorted(carpeta.glob("*_D.JPG"))
    if not jpgs:
        raise FileNotFoundError(f"sin RGB en {carpeta}")
    return jpgs[0]


def cargar_rgb(planta, mision, escala=0.5):
    """RGB de la toma, reducida a la mitad (el analisis es de color, no de borde)."""
    img = cv2.imread(str(ruta_rgb(planta, mision)))
    if img is None:
        raise FileNotFoundError(ruta_rgb(planta, mision))
    if escala != 1.0:
        img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------
# SEGMENTACION DE FOLLAJE (verde + senescente)
# --------------------------------------------------------------------------

def mascara_lona(rgb):
    """
    La lona azul. Sirve para DOS cosas, ambas necesarias:

    1. Delimitar la zona de analisis. El piso de concreto tiene tono calido
       (H ~10-25) y saturacion suficiente para colarse en la mascara de
       follaje -- validado visualmente: aparecian manchas sobre el concreto
       en las esquinas, que se contaban como hoja SECA e inflaban el
       porcentaje senescente, sobre todo en la Mision 1. La planta siempre
       esta sobre la lona, asi que restringir el analisis al interior de la
       lona elimina esa contaminacion por construccion.

    2. Servir de REFERENCIA DE ESCALA. La camara se monta a mano en la
       escalera y la distancia cambia entre misiones (verificado: en M1 la
       lona ocupa mucho mas encuadre que en M2/M3). Por eso el area de
       follaje en % del marco NO es comparable entre fechas. La lona es un
       objeto fisico de tamano constante, asi que el cociente
       follaje/lona si lo es.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S = hsv[..., 0], hsv[..., 1]
    m = ((H >= 100) & (H <= 135) & (S > 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, etiq, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, bool)
    mayor = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return etiq == mayor


def mascara_follaje(rgb, lona=None):
    """
    Follaje por tono, aceptando hoja verde Y hoja seca.

    Deliberadamente NO usa ExG: ver el docstring del modulo. Una hoja canela
    tiene ExG negativo y desapareceria de la mascara, que es exactamente el
    pixel que hay que contar aqui.

    Se analiza solo el interior del rectangulo de la lona (ver mascara_lona):
    sin ese recorte el concreto entra como hoja seca.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    m = ((H >= H_FOLLAJE[0]) & (H <= H_FOLLAJE[1]) & (S >= S_MIN) & (V >= V_MIN))

    lona = mascara_lona(rgb) if lona is None else lona
    if lona.any():
        ys, xs = np.where(lona)
        caja = np.zeros_like(m)
        caja[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
        m &= caja

    # el marcador de piedras/palito es cafe y caeria dentro: se descarta la
    # franja inferior del encuadre, donde se coloca siempre.
    corte = int(m.shape[0] * (1 - RECORTE_INFERIOR))
    m[corte:, :] = False

    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, etiq, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    salida = np.zeros_like(m, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= AREA_MIN:
            salida |= (etiq == i)
    return salida


# --------------------------------------------------------------------------
# METRICAS DE COLOR
# --------------------------------------------------------------------------

def metricas_color(rgb, mascara, lona=None):
    """Composicion de tono del follaje + indices continuos de apoyo."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0][mascara].astype(np.float64)
    n = max(H.size, 1)
    area_lona = float(lona.sum()) if lona is not None else np.nan

    R = rgb[..., 0][mascara].astype(np.float64)
    G = rgb[..., 1][mascara].astype(np.float64)
    B = rgb[..., 2][mascara].astype(np.float64)
    eps = 1e-9
    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    exg = (2 * G - R - B) / (R + G + B + eps)

    verde = ((H >= H_VERDE[0]) & (H <= H_VERDE[1])).sum()
    amarillo = ((H >= H_AMARILLO[0]) & (H < H_AMARILLO[1])).sum()
    cafe = ((H >= H_CAFE[0]) & (H < H_CAFE[1])).sum()

    return {
        "n_px_follaje": int(H.size),
        "area_follaje_pct": 100 * mascara.mean(),
        # normalizada por la lona: la unica comparable ENTRE misiones, porque
        # la distancia de camara cambia y el % del marco no lo absorbe.
        "follaje_sobre_lona_pct": 100 * H.size / area_lona if area_lona else np.nan,
        "area_lona_pct": 100 * area_lona / mascara.size if area_lona else np.nan,
        "pct_verde": 100 * verde / n,
        "pct_amarillo": 100 * amarillo / n,
        "pct_cafe": 100 * cafe / n,
        "pct_senescente": 100 * (amarillo + cafe) / n,
        "hue_medio": float(H.mean()) if H.size else np.nan,
        "gli_medio": float(gli.mean()) if H.size else np.nan,
        "exg_medio": float(exg.mean()) if H.size else np.nan,
    }


def procesar_todo():
    filas = []
    for planta in PLANTAS:
        for mision in (1, 2, 3, 4):
            try:
                rgb = cargar_rgb(planta, mision)
            except FileNotFoundError as e:
                print(f"  {planta} M{mision}: SIN FOTO ({e})")
                continue
            lona = mascara_lona(rgb)
            m = mascara_follaje(rgb, lona)
            fila = {"planta": planta, "mision": mision,
                    "fecha": FECHA_M4 if mision == 4 else VISITAS_MS[mision - 1],
                    "variedad": VARIEDAD[planta], "dosis_ug_L": DOSIS[planta]}
            fila.update(metricas_color(rgb, m, lona))
            filas.append(fila)
            print(f"  {planta} M{mision}  verde={fila['pct_verde']:5.1f}%  "
                  f"senescente={fila['pct_senescente']:5.1f}%  "
                  f"follaje/lona={fila['follaje_sobre_lona_pct']:5.1f}%", flush=True)
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# FIGURAS
# --------------------------------------------------------------------------

def fig_validacion_mascara(planta="planta_01", salida=None):
    """
    Control visual OBLIGATORIO antes de creerle a los numeros: la mascara de
    follaje sobre las 4 misiones, para confirmar que toma hoja seca y que no
    toma lona, maceta ni el palito del marcador.
    """
    fig, ax = plt.subplots(2, 4, figsize=(19, 7.4))
    for c, mision in enumerate((1, 2, 3, 4)):
        try:
            rgb = cargar_rgb(planta, mision)
        except FileNotFoundError:
            continue
        lona = mascara_lona(rgb)
        m = mascara_follaje(rgb, lona)
        met = metricas_color(rgb, m, lona)
        s = (slice(None, None, 2), slice(None, None, 2))

        ax[0, c].imshow(rgb[s]); ax[0, c].set_xticks([]); ax[0, c].set_yticks([])
        ax[0, c].set_title(f"M{mision} — color real", fontsize=10, loc="left")

        ov = np.zeros((*m[s].shape, 4))
        ov[m[s]] = [1.0, 0.0, 0.65, 0.40]
        ax[1, c].imshow(rgb[s]); ax[1, c].imshow(ov)
        ax[1, c].set_xticks([]); ax[1, c].set_yticks([])
        ax[1, c].set_title(f"máscara de follaje — {met['area_follaje_pct']:.1f}% del marco\n"
                           f"verde {met['pct_verde']:.0f}% · "
                           f"senescente {met['pct_senescente']:.0f}%",
                           fontsize=9.5, loc="left")

    fig.suptitle(f"{planta} — validación de la máscara de follaje (verde Y seco)\n"
                 "la máscara debe cubrir hoja café; NO debe tocar lona, maceta ni el marcador de piedras",
                 fontsize=12.5, y=0.995, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2)
    salida = salida or rutas.segmentacion("figuras", "rgb_color") / f"fig_validacion_{planta}.png"
    fig.savefig(salida, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


def fig_trayectoria(df, salida=None):
    """% de follaje verde por planta, las 4 misiones. La figura principal."""
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.6))
    cmap = plt.cm.viridis
    for p in PLANTAS:
        s = df[df.planta == p].sort_values("mision")
        if s.empty:
            continue
        col = cmap(DOSIS[p] / 3.0)
        estilo = "-" if VARIEDAD[p] == "Nacional" else "--"
        marca = "o" if DOSIS[p] > 0 else "s"
        eje = ax[0] if VARIEDAD[p] == "Nacional" else ax[1]
        eje.plot(s.mision, s.pct_verde, estilo, marker=marca, color=col,
                 lw=2, ms=7, label=f"{p.replace('planta_','P')} · {DOSIS[p]} µg/L"
                                   + (" (control)" if DOSIS[p] == 0 else ""))
    for i, (eje, titulo) in enumerate(zip(ax, ["Nacional (P01–P05)", "CCN51 (P06–P08)"])):
        eje.axvspan(3, 4, color="0.85", alpha=.55, zorder=0)
        eje.text(3.5, 24, "ventana sin\ndatos MS",
                 fontsize=8.5, color="0.35", va="bottom", ha="center")
        eje.set_ylim(20, 102)
        eje.set_xticks([1, 2, 3, 4])
        eje.set_xticklabels(["M1\n07-06", "M2\n07-14", "M3\n07-20", "M4\n08-04"])
        eje.set_ylabel("% del follaje que sigue verde" if i == 0 else "")
        eje.set_title(titulo, fontsize=11)
        eje.grid(alpha=.3)
        eje.legend(fontsize=8.5, loc="lower left")
    fig.suptitle("Decoloración del follaje, sólo RGB — las 4 misiones\n"
                 "el estudio de índices cubre M1–M3; la franja gris es la ventana que nunca se midió",
                 fontsize=12.5, y=1.0, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    salida = salida or rutas.segmentacion("figuras", "rgb_color") / "fig_trayectoria_verde.png"
    fig.savefig(salida, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


def fig_area_follaje(df, salida=None):
    """
    Area de follaje normalizada por la lona -- lo que GNDVI NO puede ver.

    GNDVI es una medida INTENSIVA: promedia el color de los pixeles de hoja
    que sobreviven, y no sabe cuantos son. Si una planta pierde la mitad de
    sus hojas pero las que quedan siguen verdes, GNDVI no se mueve. Esta
    figura mide lo otro: CUANTA hoja hay.

    La normalizacion por lona es obligatoria (la camara se monta a mano);
    verificado que la lona ocupa 62-65 % del marco en las 4 misiones, o sea
    que la distancia fue consistente y el cociente es interpretable.
    """
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=True)
    for p in PLANTAS:
        s = df[df.planta == p].sort_values("mision")
        eje = ax[0] if VARIEDAD[p] == "Nacional" else ax[1]
        eje.plot(s.mision, s.follaje_sobre_lona_pct,
                 "-" if VARIEDAD[p] == "Nacional" else "--",
                 marker="o" if DOSIS[p] > 0 else "s",
                 color=plt.cm.viridis(DOSIS[p] / 3.0), lw=2, ms=7,
                 label=f"{p.replace('planta_','P')} · {DOSIS[p]} µg/L"
                       + (" (control)" if DOSIS[p] == 0 else ""))
    for i, (eje, tit) in enumerate(zip(ax, ["Nacional (P01–P05)", "CCN51 (P06–P08)"])):
        eje.axvspan(3, 4, color="0.85", alpha=.55, zorder=0)
        eje.set_xticks([1, 2, 3, 4])
        eje.set_xticklabels(["M1\n07-06", "M2\n07-14", "M3\n07-20", "M4\n08-04"])
        eje.set_ylabel("área de follaje / área de lona  (%)" if i == 0 else "")
        eje.set_title(tit, fontsize=11); eje.grid(alpha=.3)
        eje.legend(fontsize=8.5)
    fig.suptitle("Área de follaje normalizada por la lona — lo que GNDVI no puede ver\n"
                 "las Nacional pierden hoja desde M1; las CCN51 crecen. GNDVI mide el color "
                 "de la hoja que queda, no cuánta queda",
                 fontsize=12.5, y=1.0, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    salida = salida or rutas.segmentacion("figuras", "rgb_color") / "fig_area_follaje.png"
    fig.savefig(salida, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


def fig_rgb_vs_gndvi(df, salida=None):
    """
    Contraste directo: colorimetria RGB contra GNDVI, en M1-M3 (donde ambos
    existen). Responde la pregunta de Victor: si la planta perdio clorofila
    entre M1 y M3, GNDVI deberia haberlo visto.
    """
    med = pd.read_csv(rutas.tabla("indices_maestro", "exg"))
    med["mision"] = med.visita.map({v: i + 1 for i, v in enumerate(VISITAS_MS)})
    d = df[df.mision <= 3].merge(med[["planta", "mision", "GNDVI_mediana"]],
                                 on=["planta", "mision"], how="inner")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    for p in PLANTAS:
        s = d[d.planta == p].sort_values("mision")
        ax[0].plot(s.mision, s.pct_verde, "-o", ms=5, lw=1.6, alpha=.8,
                   color=plt.cm.viridis(DOSIS[p] / 3.0))
        ax[1].plot(s.mision, s.GNDVI_mediana, "-o", ms=5, lw=1.6, alpha=.8,
                   color=plt.cm.viridis(DOSIS[p] / 3.0))
    for eje, tit, ylab in ((ax[0], "Color visible (RGB)", "% del follaje verde"),
                           (ax[1], "GNDVI (multiespectral)", "GNDVI mediana")):
        eje.set_xticks([1, 2, 3])
        eje.set_xticklabels(["M1", "M2", "M3"])
        eje.set_title(tit, fontsize=11); eje.set_ylabel(ylab); eje.grid(alpha=.3)

    r = np.corrcoef(d.pct_verde, d.GNDVI_mediana)[0, 1]
    ax[2].scatter(d.pct_verde, d.GNDVI_mediana, s=55,
                  c=[plt.cm.viridis(DOSIS[p] / 3.0) for p in d.planta],
                  edgecolor="0.25", zorder=3)
    ax[2].set_xlabel("% del follaje verde (RGB)")
    ax[2].set_ylabel("GNDVI mediana")
    ax[2].set_title(f"¿Coinciden?  r = {r:+.3f}  (n = {len(d)} tomas)", fontsize=11)
    ax[2].grid(alpha=.3)

    fig.suptitle("Colorimetría RGB vs. GNDVI en las misiones donde existen ambos (M1–M3)\n"
                 "si el color visible tampoco cae en esta ventana, el rango angosto de GNDVI "
                 "no es un fallo del índice",
                 fontsize=12.5, y=1.0, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    salida = salida or rutas.segmentacion("figuras", "rgb_color") / "fig_rgb_vs_gndvi.png"
    fig.savefig(salida, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")
    return r, d


def fig_contacto_m4(salida=None):
    """Las 8 plantas de la Mision 4 en una lamina, rotuladas con dosis."""
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.2))
    for i, planta in enumerate(PLANTAS):
        eje = ax[i // 4, i % 4]
        try:
            rgb = cargar_rgb(planta, 4, escala=0.35)
        except FileNotFoundError:
            continue
        lona = mascara_lona(rgb)
        m = mascara_follaje(rgb, lona)
        met = metricas_color(rgb, m, lona)
        h, w = rgb.shape[:2]
        eje.imshow(rgb[int(h * .18):int(h * .82), int(w * .22):int(w * .78)])
        eje.set_xticks([]); eje.set_yticks([])
        etiq = "control" if DOSIS[planta] == 0 else f"{DOSIS[planta]} µg/L"
        eje.set_title(f"{planta.replace('planta_','P')} · {VARIEDAD[planta]} · {etiq}\n"
                      f"verde {met['pct_verde']:.0f}% · senescente {met['pct_senescente']:.0f}%",
                      fontsize=10, loc="left")
    fig.suptitle("Misión 4 (2026-08-04) — las 8 plantas, identificadas por el marcador de piedras\n"
                 "esta fecha NO tiene bandas multiespectrales: nunca entró al cálculo de índices",
                 fontsize=12.5, y=0.998, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    salida = salida or rutas.segmentacion("figuras", "rgb_color") / "fig_contacto_mision4.png"
    fig.savefig(salida, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print("Comparativa colorimetrica RGB, 4 misiones (incluye la Mision 4)")
    print("=" * 72)

    df = procesar_todo()
    ruta = rutas.segmentacion("tablas", "rgb_color") / "color_rgb_misiones.csv"
    df.to_csv(ruta, index=False)
    print(f"\n{ruta}  ({len(df)} filas)")

    print("\n--- % de follaje verde, promedio por mision ---")
    print(df.groupby("mision")[["pct_verde", "pct_senescente",
                                "area_follaje_pct"]].mean().round(1).to_string())

    print("\n--- caida de verde por planta (M1 -> M3 -> M4) ---")
    piv = df.pivot(index="planta", columns="mision", values="pct_verde")
    piv["dosis"] = [DOSIS[p] for p in piv.index]
    piv["variedad"] = [VARIEDAD[p] for p in piv.index]
    piv["M1_a_M3"] = piv[3] - piv[1]
    piv["M3_a_M4"] = piv[4] - piv[3]
    print(piv.round(1).to_string())

    print("\n--- correlacion con la dosis (Nacional, n=5) ---")
    nac = piv[piv.variedad == "Nacional"]
    for col in ("M1_a_M3", "M3_a_M4"):
        r = np.corrcoef(nac.dosis, nac[col])[0, 1]
        print(f"  {col}: r = {r:+.3f}")

    print("\nFiguras...")
    for planta in ("planta_01", "planta_05"):
        fig_validacion_mascara(planta)
    fig_contacto_m4()
    fig_trayectoria(df)
    fig_area_follaje(df)
    r, d = fig_rgb_vs_gndvi(df)
    print(f"\ncorrelacion RGB(%verde) vs GNDVI en M1-M3: r = {r:+.3f}")
