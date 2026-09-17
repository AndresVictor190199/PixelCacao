"""
02_mascara_e_indices.py
=======================
A partir del cubo de reflectancia (salida del script 01):
    1. Aisla los pixeles que son HOJA SANA E ILUMINADA
       (descarta fondo, sombra propia y reflejos especulares)
    2. Calcula los indices de vegetacion computables con el Mavic 3M
    3. Extrae un valor agregado por region de interes (= por hoja muestreada)

Este es el paso que mas impacto tiene en la calidad del ajuste final.
Un solo pixel de fondo mezclado dentro de la ROI arrastra el indice.

Requisitos: numpy, opencv-python, scikit-image, matplotlib
"""

from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_otsu

BANDAS = ["G", "R", "RE", "NIR"]
IDX = {b: i for i, b in enumerate(BANDAS)}


# --------------------------------------------------------------------------
# PASO 2.0 - DIAGNOSTICO: FONDO DE PLASTICO VS HOJA REAL
# --------------------------------------------------------------------------

def diagnostico_reflectancia_roi(cubo, roi, indices=None, etiqueta=""):
    """
    Imprime estadisticas de reflectancia e indices dentro de una ROI
    marcada a mano. Util para responder una pregunta concreta: "¿el
    plastico azul del fondo se comporta como vegetacion en NDVI/GNDVI?"

    Como usarlo: marca con cv2.selectROI (o a mano, mirando la imagen)
    un rectangulo que sea SOLO plastico azul, sin ninguna hoja dentro,
    y corre esto. Repite con una ROI de hoja sana. Compara los dos
    resultados lado a lado -- si el NDVI y el GNDVI del plastico quedan
    claramente por debajo de los de la hoja, el doble criterio de
    mascara_hoja() ya resuelve el problema y no hace falta nada mas.
    Si el plastico se acerca sospechosamente a los valores de hoja,
    hay que subir gndvi_min manualmente para ESTA sesion de captura.

    Parametros
    ----------
    cubo    : el cubo (H, W, 4) de reflectancia de una toma
    roi     : (x, y, w, h) de la zona a inspeccionar
    indices : dict de calcular_indices(cubo), o None para calcularlo aqui
    etiqueta: texto libre para identificar la ROI en el print (ej.
              "plastico azul" o "hoja sana planta 3")
    """
    if indices is None:
        indices = calcular_indices(cubo)
    x, y, w, h = roi
    print(f"--- {etiqueta or 'ROI'} ({x},{y},{w},{h}), {w*h} pixeles ---")
    for banda in BANDAS:
        v = cubo[y:y + h, x:x + w, IDX[banda]]
        pct_nan = 100 * np.isnan(v).sum() / v.size
        v_ok = v[np.isfinite(v)]
        if v_ok.size == 0:
            print(f"  reflectancia {banda:3s}: TODO NaN/saturado ({pct_nan:.1f}%)")
            continue
        print(f"  reflectancia {banda:3s}: mediana={np.median(v_ok):.4f}  "
              f"rango=[{v_ok.min():.4f}, {v_ok.max():.4f}]  "
              f"NaN/saturado={pct_nan:.1f}%")
    for nombre_ind in ["NDVI", "GNDVI", "CI_RE", "CI_green"]:
        v = indices[nombre_ind][y:y + h, x:x + w]
        pct_nan = 100 * np.isnan(v).sum() / v.size
        v_ok = v[np.isfinite(v)]
        if v_ok.size == 0:
            print(f"  {nombre_ind:10s}: TODO NaN/saturado ({pct_nan:.1f}%)")
            continue
        print(f"  {nombre_ind:10s}: mediana={np.median(v_ok):.4f}  "
              f"NaN/saturado={pct_nan:.1f}%")


# --------------------------------------------------------------------------
# PASO 2.1 - INDICES
# --------------------------------------------------------------------------

def calcular_indices(cubo, eps=1e-6):
    """
    Calcula los indices computables con las 4 bandas del Mavic 3M.

    NOTA SOBRE EL BORDE ROJO: la banda RE del M3M esta centrada en 730 nm,
    no en 705-717 nm como en MicaSense. Esta mas arriba en la pendiente del
    borde rojo, cerca del hombro NIR, asi que el rango dinamico de CI_RE es
    menor. Los coeficientes publicados en la literatura NO son transferibles.

    NO se incluyen MCARI ni TCARI/OSAVI: requieren una banda en 700 nm que
    este sensor no tiene.
    """
    G   = cubo[..., IDX["G"]]
    R   = cubo[..., IDX["R"]]
    RE  = cubo[..., IDX["RE"]]
    NIR = cubo[..., IDX["NIR"]]

    return {
        # --- familia razon simple: casi lineal frente a clorofila ---
        "CI_RE":    NIR / (RE + eps) - 1.0,
        "CI_green": NIR / (G + eps) - 1.0,

        # --- familia normalizada: acotada, satura antes ---
        "NDRE":  (NIR - RE) / (NIR + RE + eps),
        "GNDVI": (NIR - G)  / (NIR + G + eps),
        "NDVI":  (NIR - R)  / (NIR + R + eps),   # solo para mascara

        # --- razones adicionales, utiles como predictores extra ---
        "CVI":     NIR * R / (G ** 2 + eps),
        "RE_R":    RE / (R + eps),
        "MSR_RE":  (NIR / (RE + eps) - 1) / (np.sqrt(NIR / (RE + eps)) + 1),
    }


# --------------------------------------------------------------------------
# PASO 2.2 - MASCARA DE HOJA VALIDA
# --------------------------------------------------------------------------

def mascara_hoja(cubo, ndvi_min=None, gndvi_min=None, ci_re_max=None,
                 pct_sombra=15, pct_especular=99.5, cierre_px=5, area_min_px=500,
                 area_prop_min=0.12, erosion_extra=2):
    """
    Devuelve una mascara booleana con los pixeles utilizables.

    Cinco filtros encadenados:

    1. VEGETACION (triple criterio). NDVI solo no basta cuando el fondo es
       plastico de color -- un objeto AZUL absorbe rojo (baja rho_R) igual
       que una hoja sana, y muchos plasticos reflejan bastante en NIR por
       estructura superficial, no por pigmento. Esa combinacion puede dar
       un NDVI que Otsu clasifica como "vegetacion" sin serlo.
       Se exige ADEMAS que pase el umbral de GNDVI (contraste verde-NIR).
       PERO en este dataset ni siquiera eso alcanza: diagnostico_reflectancia_roi()
       sobre tomas reales (planta_01, Mision 1 soleada y Mision 3 nublada)
       dio NDVI y GNDVI del fondo PRACTICAMENTE IGUALES a los de hoja sana
       (Mision 1: NDVI fondo=0.697 vs hoja=0.715; GNDVI fondo=0.530 vs
       hoja=0.526). No es un problema de umbral -- las dos poblaciones se
       superponen en ambos indices, subir gndvi_min no lo arregla.
       Lo que si separo fue CI_RE = NIR/RE - 1 (Mision 1: fondo=4.38 vs
       hoja=0.26 -- 17x de diferencia), aunque mas debil en Mision 3
       (fondo=4.19 vs hoja=3.39), probablemente porque el fondo tiene
       reflectancia absoluta muy baja (cerca del piso de ruido del sensor,
       ~0.0003-0.002) y los indices tipo razon se vuelven ruidosos ahi.
       Se agrega como tercer criterio (umbral automatico Otsu, igual que
       NDVI/GNDVI): un pixel se acepta si CI_RE < ci_re_max. Los pixeles
       con RE saturada (NaN, ver UMBRAL_SATURACION en el script 01) NO se
       excluyen por este criterio -- saturacion es un problema de la banda
       RE, no evidencia de que el pixel sea fondo, y excluirlos aqui
       agravaria el Problema B (perdida de hoja) en vez de arreglar el A.
       VALIDACION PARCIAL: esto se calibro con solo 2 tomas de 2 misiones
       distintas (ver CLAUDE.md); revisa los mapas *_CI_RE.png despues de
       correr el lote completo para confirmar que no esta comiendose hoja
       real en otras tomas/misiones.

    2. SOMBRA PROPIA. Los pixeles de hoja auto-sombreada tienen la misma
       FORMA espectral pero mucho menos brillo. Como el panel calibra la
       irradiancia de la parte iluminada, la sombra queda subestimada.
       Se descarta el percentil inferior de NIR dentro de la vegetacion.

    3. ESPECULAR. Reflejos de la cuticula: son reflexion superficial que no
       atraviesa el mesofilo, o sea que NO contiene informacion de pigmentos.
       Aparecen como brillo alto simultaneo en todas las bandas, lo que baja
       el NDVI. Se descarta el percentil superior de la suma de bandas.

    4. MORFOLOGIA + TAMANO RELATIVO. Cierre + apertura para eliminar
       pixeles sueltos y, sobre todo, la orla de borde de hoja donde hay
       mezcla espectral con el fondo (el peor contaminante en imagenes de
       corta distancia). Despues de eso, `connectedComponentsWithStats()`
       sobre lo que sobrevive: la planta forma un blob contiguo dominante;
       el fondo que se cuela por el criterio (1) (confirmado con numeros
       reales via test_diagnostico_completo.py sobre planta_06 y planta_08,
       Mision 3 -- ver CLAUDE.md) aparece como islas mucho mas chicas y
       DESCONECTADAS de la planta, tipicamente cerca de los bordes del
       encuadre. Se descarta cualquier blob que sea menor que
       `area_min_px` EN VALOR ABSOLUTO O menor que `area_prop_min` del
       blob mas grande de la toma (por defecto 12%) -- lo segundo es
       relativo a cada toma para no penalizar plantas chicas. ANTES de
       esto se aplica una apertura extra (erosion + dilatacion,
       `erosion_extra` iteraciones) para cortar islas de fondo unidas al
       blob de la planta por un hilo delgado de pixeles -- un caso real
       encontrado en planta_01_2026-07-14 que el filtro de area por si
       solo no detecta, porque el hilo hace que cuente como un unico
       blob grande.

       LIMITACION CONOCIDA, sin arreglo limpio todavia: este filtro
       tambien descarta lobulos de hoja real que quedaron desconectados
       del blob principal (por sombra entre capas de hojas, huecos en la
       erosion, o simplemente porque la hoja de abajo no es visible desde
       arriba mas que en fragmentos). Se probaron dos alternativas antes
       de aceptar esto:
       (a) bajar `area_prop_min` mas -- no se puede: el fondo colado mas
           grande confirmado (planta_06, Mision 3) media 9.3% del blob
           principal, asi que cualquier umbral por debajo de eso reabre
           el Problema A.
       (b) recorte rectangular por planta antes de la mascara espectral
           -- tampoco funciona limpio: se probo con margenes de 150 a
           400 px alrededor del area ya detectada, y en todos los casos
           el fondo colado conocido de planta_06 caia PARCIAL o
           TOTALMENTE dentro del rectangulo (esta geometricamente cerca
           de donde tambien hay hoja real, no lejos como el resto del
           fondo) -- un margen chico no rescata hoja real, uno grande no
           excluye el fondo.
       Se opto por `area_prop_min=0.12` (el minimo seguro contra el
       fondo confirmado, bajado desde 0.15) como compromiso. Impacto
       medido en las 24 tomas: pierde 5-23% de los pixeles de la mascara
       (tipicamente 10-20%), y baja la mediana de GNDVI en 0.00-0.03
       (siempre en la misma direccion -- el material descartado tiende a
       tener GNDVI un poco MAS alto que el que sobrevive, consistente
       con que gran parte de lo descartado es hoja real, no fondo). El
       efecto es chico frente a la diferencia entre plantas (rango total
       ~0.11) pero es real y sistematico -- documentado en CLAUDE.md.
    """
    G   = cubo[..., IDX["G"]]
    R   = cubo[..., IDX["R"]]
    RE  = cubo[..., IDX["RE"]]
    NIR = cubo[..., IDX["NIR"]]
    ndvi = (NIR - R) / (NIR + R + 1e-6)
    ndvi = np.nan_to_num(ndvi, nan=-1.0)
    gndvi = (NIR - G) / (NIR + G + 1e-6)
    gndvi = np.nan_to_num(gndvi, nan=-1.0)
    ci_re = NIR / (RE + 1e-6) - 1.0

    # (1) vegetacion -- triple criterio NDVI Y GNDVI Y (CI_RE bajo O RE saturada)
    if ndvi_min is None:
        finito = ndvi[np.isfinite(ndvi)]
        ndvi_min = threshold_otsu(finito)
        print(f"  umbral NDVI automatico (Otsu) = {ndvi_min:.3f}")
    if gndvi_min is None:
        finito_g = gndvi[np.isfinite(gndvi)]
        gndvi_min = threshold_otsu(finito_g)
        print(f"  umbral GNDVI automatico (Otsu) = {gndvi_min:.3f}")
    if ci_re_max is None:
        finito_ci = ci_re[np.isfinite(ci_re)]
        # recorte a percentil 1-99: valores de RE cerca del piso de ruido
        # (fondo muy oscuro) pueden disparar CI_RE a cientos y arruinar el
        # histograma que usa Otsu para encontrar el corte.
        lo, hi = np.percentile(finito_ci, [1, 99])
        ci_re_max = threshold_otsu(np.clip(finito_ci, lo, hi))
        print(f"  umbral CI_RE automatico (Otsu) = {ci_re_max:.3f}")

    criterio_ci_re = np.isnan(ci_re) | (ci_re < ci_re_max)
    veg = (ndvi > ndvi_min) & (gndvi > gndvi_min) & criterio_ci_re

    # (2) sombra propia
    if veg.sum() == 0:
        raise ValueError("La mascara de vegetacion salio vacia.")
    corte_sombra = np.percentile(NIR[veg], pct_sombra)
    veg &= NIR > corte_sombra

    # (3) reflejo especular
    brillo = np.nansum(cubo, axis=2)
    corte_esp = np.percentile(brillo[veg], pct_especular)
    veg &= brillo < corte_esp

    # (4) morfologia: erosionar es clave para matar la orla de borde
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cierre_px, cierre_px))
    m = cv2.morphologyEx(veg.astype(np.uint8), cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.erode(m, k, iterations=2)          # retranquea el borde de hoja

    # apertura extra: a veces una isla de fondo queda unida al blob de la
    # planta por un "hilo" delgado de pixeles (confirmado en
    # planta_01_2026-07-14: una linea de fondo arriba del encuadre
    # conectada asi al blob principal -- sobrevivio el filtro de tamano
    # de mas abajo porque, al estar unida por el hilo, cuenta como parte
    # de un unico blob grande). La reconstruccion morfologica NO sirve
    # para esto -- si el hilo sigue presente en la mascara, reconstruir
    # por dilatacion geodesica vuelve a rellenarlo enterito en cuanto
    # toca una semilla, sin importar que tan delgado sea (se probo y
    # confirmo con un caso sintetico). Lo que si corta el hilo es una
    # APERTURA mas fuerte (erosionar N veces y volver a dilatar N veces
    # con el mismo kernel): el hilo desaparece en la erosion y, a
    # diferencia de la reconstruccion, la dilatacion posterior no lo
    # recupera porque ya no queda ningun pixel del hilo en pie desde
    # donde crecer. Encoge levemente el borde real de hoja (~1-2%,
    # verificado en pruebas sinteticas) pero eso es aceptable frente a
    # dejar pasar fondo.
    if erosion_extra > 0:
        m = cv2.erode(m, k, iterations=erosion_extra)
        m = cv2.dilate(m, k, iterations=erosion_extra)

    # descarta manchas pequenas y las islas de fondo desconectadas de la
    # planta: area absoluta minima Y area relativa al blob mas grande
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    area_max = int(areas.max()) if areas.size else 0
    area_corte = max(area_min_px, area_prop_min * area_max)
    print(f"  blob mas grande = {area_max:,} px  ->  corte por tamano = "
          f"{area_corte:,.0f} px ({area_prop_min:.0%} del mas grande, o "
          f"{area_min_px} px, lo que sea mayor)")
    salida = np.zeros_like(m, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= area_corte:
            salida |= (etiquetas == i)

    print(f"  pixeles validos: {salida.sum():,} "
          f"({100 * salida.sum() / salida.size:.1f} % del encuadre)")
    return salida


# --------------------------------------------------------------------------
# PASO 2.3 - EXTRACCION POR ROI
# --------------------------------------------------------------------------

def marcar_rois(cubo, n_rois):
    """
    Marca a mano las hojas que enviaste al laboratorio.

    CRITICO: la ROI debe cubrir EXACTAMENTE la misma zona de la que sacaste
    el disco foliar. La clorofila varia dentro de una misma hoja (mas alta
    cerca de la nervadura central, mas baja en el apice). Si mides el indice
    en un sitio y extraes el disco en otro, ese error entra directo en el
    ajuste y no hay forma de recuperarlo despues.

    Sugerencia practica: marca el disco con un rotulador indeleble ANTES de
    la toma; asi lo ves en la imagen RGB y sabes exactamente donde recortar.
    """
    NIR = cubo[..., IDX["NIR"]]
    vis = (NIR - np.nanmin(NIR)) / (np.nanmax(NIR) - np.nanmin(NIR) + 1e-9)
    vis = (vis * 255).astype(np.uint8)
    rois = cv2.selectROIs("Marca cada hoja muestreada, ENTER tras cada una",
                          vis, showCrosshair=True)
    cv2.destroyAllWindows()
    if len(rois) != n_rois:
        print(f"  AVISO: marcaste {len(rois)} ROIs y esperabas {n_rois}")
    return rois


def agregar_roi(indices, mascara, roi, min_pixeles=200):
    """
    Resume una ROI en un valor por indice.

    Se usa la MEDIANA, no la media: es robusta frente a los pocos pixeles
    anomalos que sobreviven al enmascarado (bordes, reflejos residuales).

    Devuelve tambien n_pixeles y la desviacion robusta (MAD), que sirven
    como criterio de control de calidad: una ROI con MAD alta indica
    heterogeneidad o contaminacion y conviene descartarla del ajuste.
    """
    x, y, w, h = roi
    sub_mask = mascara[y:y + h, x:x + w]
    n = int(sub_mask.sum())
    if n < min_pixeles:
        return None

    fila = {"n_pixeles": n}
    for nombre, mapa in indices.items():
        v = mapa[y:y + h, x:x + w][sub_mask]
        v = v[np.isfinite(v)]
        fila[nombre] = float(np.median(v))
        fila[f"{nombre}_mad"] = float(np.median(np.abs(v - np.median(v))))
    return fila


# --------------------------------------------------------------------------
# PASO 2.4 - ORQUESTADOR
# --------------------------------------------------------------------------

def procesar_cubo(ruta_npy, ids_hojas):
    """
    Devuelve una lista de dicts, uno por hoja muestreada, lista para
    concatenar en un DataFrame y unir con los datos de laboratorio.
    """
    cubo = np.load(str(ruta_npy))
    print(f"\n{Path(ruta_npy).name}")
    indices = calcular_indices(cubo)
    mascara = mascara_hoja(cubo)
    rois = marcar_rois(cubo, len(ids_hojas))

    filas = []
    for id_hoja, roi in zip(ids_hojas, rois):
        fila = agregar_roi(indices, mascara, roi)
        if fila is None:
            print(f"  {id_hoja}: descartada (pocos pixeles validos)")
            continue
        fila["id_hoja"] = id_hoja
        fila["toma"] = Path(ruta_npy).stem
        filas.append(fila)
        print(f"  {id_hoja}: CI_RE = {fila['CI_RE']:.3f} "
              f"(n={fila['n_pixeles']}, MAD={fila['CI_RE_mad']:.3f})")
    return filas


if __name__ == "__main__":
    # import pandas as pd
    # filas = []
    # filas += procesar_cubo("cubos/toma_0012.npy", ["H001", "H002", "H003"])
    # filas += procesar_cubo("cubos/toma_0013.npy", ["H004", "H005"])
    # pd.DataFrame(filas).to_csv("indices_por_hoja.csv", index=False)
    pass
