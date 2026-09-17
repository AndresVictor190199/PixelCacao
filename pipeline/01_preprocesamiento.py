"""
01_preprocesamiento.py
======================
Convierte las imágenes crudas monobanda del DJI Mavic 3M en un cubo
multiespectral de REFLECTANCIA, co-registrado banda a banda.

Bandas del Mavic 3M:
    G   550 nm +/- 16
    R   650 nm +/- 16
    RE  730 nm +/- 16
    NIR 860 nm +/- 26
Resolucion: 2592 x 1944, 16 bits, TIFF monocanal.

Nomenclatura de archivos del M3M:
    DJI_YYYYMMDDHHMMSS_NNNN_MS_G.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_MS_R.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_MS_RE.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_MS_NIR.TIF
    DJI_YYYYMMDDHHMMSS_NNNN_D.JPG        <- RGB

Estrategia radiométrica adoptada:
    NO se utilizó panel de calibracion en ninguna de las 4 visitas procesadas
    (montaje fijo en escalera, sin panel en campo). Se usa
    procesar_toma(..., modo="sin_panel"): cada banda se normaliza por su
    propia ganancia x tiempo de exposicion y después por la irradiancia
    leída del XMP (ver dn_a_pseudo_reflectancia() e Irradiance en el paso
    1.1), dando reflectancia RELATIVA, no absoluta. El modo "panel"
    (método de línea empírica de un punto, más abajo) sigue implementado
    por si en el futuro se lleva un panel al campo, pero no se usa en
    esta comparación.

Requisitos:
    pip install numpy opencv-python tifffile matplotlib

Autor: Victor Berrazueta.
"""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import tifffile

# --------------------------------------------------------------------------
# CONFIGURACION
# --------------------------------------------------------------------------

BANDAS = ["G", "R", "RE", "NIR"]          # orden fijo en todo el pipeline
BANDA_REFERENCIA = "NIR"                  # banda base para el co-registro

# Umbral de saturacion (DN crudo, 16 bits, maximo posible = 65535). Un
# pixel con DN por encima de esto se considera saturado -- el sensor
# "se quedo corto" y la reflectancia real era mas alta de lo que pudo
# registrar. Confirmado en tus datos: la banda RE puede tener hasta 12%
# de la imagen saturada en tomas con poca luz (ganancia alta). Esos
# pixeles se marcan como NaN y se excluyen de todo calculo posterior --
# no hay forma de "corregir" un valor saturado, la informacion real ya
# se perdio en el sensor.
UMBRAL_SATURACION = 60000

# Ruta al ejecutable de exiftool. Si "exiftool" a secas ya funciona para ti
# desde cualquier carpeta de PowerShell (verificalo con "exiftool -ver"),
# dejalo asi. Si no, reemplaza por la ruta completa a tu instalacion, por
# ejemplo:
#     EXIFTOOL_PATH = r"C:\Users\vic_a\exiftool\exiftool.exe"
# Usar la ruta completa evita depender de que el PATH del sistema este
# bien configurado -- mas robusto y sin pasos de configuracion adicionales.
EXIFTOOL_PATH = r"C:\Users\vic_a\exiftool\exiftool.exe"

# Reflectancia nominal del panel de calibracion en cada banda.
# ---> REEMPLAZAR con los valores del certificado de TU panel. <---
# Un panel Spectralon de laboratorio trae una tabla por longitud de onda;
# el panel que viene con el M3M trae un valor unico aproximado.
RHO_PANEL = {"G": 0.508, "R": 0.507, "RE": 0.506, "NIR": 0.505}


# Nivel de negro. Confirmado en tus metadatos reales: 3200, identico y
# estable en las 11 tomas revisadas hasta ahora (3 misiones + 8 plantas
# de la Mision 1). Si en algun momento ves un valor distinto en
# volcar_metadatos(), es la senal de que el sensor se recalibro y hay que
# actualizar esto -- o mejor, leerlo por archivo en vez de asumirlo fijo.
BLACK_LEVEL_DEFAULT = 3200.0


# --------------------------------------------------------------------------
# PASO 1.1 - INSPECCION DE METADATOS
# --------------------------------------------------------------------------

def volcar_metadatos(ruta_tif):
    """
    Imprime todos los tags EXIF/XMP de una imagen.

    Ejecutalo UNA VEZ sobre una de tus imagenes antes de nada mas.
    DJI no documenta consistentemente los nombres de sus tags y cambian
    entre firmwares, asi que hay que mirarlos, no asumirlos.

    Requiere exiftool instalado:
        sudo apt install libimage-exiftool-perl
        pip install pyexiftool

    Tags que interesan:
        BlackLevel / BlackCurrent  -> nivel de negro del sensor
        VignettingData             -> coeficientes del polinomio de vineteo
        SensorGain, ExposureTime   -> solo si NO usas panel en encuadre
        Irradiance                 -> lectura del sensor de luz superior
        CaptureUUID                -> agrupa las 4 bandas de una misma toma
    """
    salida = subprocess.run(
        [EXIFTOOL_PATH, "-j", "-G", str(ruta_tif)],
        capture_output=True, text=True, check=True,
    )
    meta = json.loads(salida.stdout)[0]
    for clave, valor in sorted(meta.items()):
        print(f"{clave:55s} = {valor}")
    return meta


def leer_irradiancia(ruta_tif):
    """
    Lee el valor del tag XMP 'Irradiance' de UNA banda de UNA toma.

    Cada TIFF trae su PROPIO valor (el sensor de luz solar del M3M filtra
    por las mismas 4 bandas que la camara), asi que hay que leerlo banda
    por banda, no una vez por toma.

    IMPORTANTE (ver tu metadato: 'Is Normalized: 0'): este numero NO esta
    en unidades fisicas (no es W/m2). Es una escala interna del sensor,
    coherente entre tus propias imagenes, pero sin significado fuera de
    ese ecosistema. Sirve como FACTOR DE CORRECCION RELATIVO entre tomas
    (dividir por el compensa cambios de luz ambiente de una visita a
    otra), no como una medicion de irradiancia solar que puedas citar
    en unidades fisicas en el paper.

    Devuelve None si el tag no existe en el archivo (banda mal capturada,
    sensor solar sin lectura valida, etc.) para que puedas detectarlo y
    decidir que hacer con esa toma en particular.
    """
    salida = subprocess.run(
        [EXIFTOOL_PATH, "-XMP:Irradiance", "-s3", str(ruta_tif)],
        capture_output=True, text=True, check=True,
    )
    texto = salida.stdout.strip().splitlines()
    if not texto:
        return None
    return float(texto[0])


def leer_parametros_camara(ruta_tif):
    """
    Lee SensorGain y ExposureTime (XMP, en microsegundos) de UNA banda.

    Por que hace falta esto ANTES de dividir por Irradiance: el DN crudo
    ya viene amplificado por la ganancia que la auto-exposicion eligio
    para esa toma especifica (en tus 3 misiones: 3.55, 8.58 y 11.38 -
    hasta 3.2x de diferencia). Si divides el DN directamente por
    Irradiance sin descontar antes esa ganancia, estarias corrigiendo
    la iluminacion DOS VECES de forma inconsistente: una vez porque la
    camara ya auto-compenso al capturar, y otra porque Irradiance vuelve
    a c orregir por el mismo cambio de luz. Hay que dejar el DN en una
    escala "por unidad de ganancia y tiempo" antes del segundo paso:

        DN_normalizado = (DN - BlackLevel) / (SensorGain * ExposureTime)
        pseudo_reflectancia = DN_normalizado / Irradiance

    En tus datos el ExposureTime (obturador) se mantuvo fijo en 1/500 en
    las 3 misiones -- solo la ganancia compenso -- pero no asumas que
    siempre sera asi; por eso se lee y se usa explicitamente.

    Devuelve (sensor_gain, exposure_time_us) o (None, None) si faltan.
    """
    salida = subprocess.run(
        [EXIFTOOL_PATH, "-XMP:SensorGain", "-XMP:ExposureTime", "-s3", str(ruta_tif)],
        capture_output=True, text=True, check=True,
    )
    valores = salida.stdout.strip().splitlines()
    if len(valores) < 2:
        return None, None
    return float(valores[0]), float(valores[1])


# --------------------------------------------------------------------------
# PASO 1.2 - LECTURA Y CORRECCION DE PLANO
# --------------------------------------------------------------------------

def leer_banda(ruta_tif):
    """Lee un TIFF monobanda de 16 bits y lo devuelve como float64."""
    img = tifffile.imread(str(ruta_tif)).astype(np.float64)
    if img.ndim != 2:
        raise ValueError(f"{ruta_tif} no es monobanda (shape={img.shape})")
    return img


def construir_flat_field(rutas_uniformes, black_level=BLACK_LEVEL_DEFAULT):
    """
    Construye un mapa de ganancia por pixel (flat field) empiricamente.

    Por que empirico y no el polinomio de DJI: la convencion exacta de
    VignettingData (orden de coeficientes, centro optico, normalizacion
    del radio) no esta documentada de forma fiable y equivocarse introduce
    un error radial sistematico dificil de detectar.

    COMO CAPTURAR LAS IMAGENES UNIFORMES:
        Llena todo el encuadre con una superficie de brillo uniforme
        (el panel de calibracion muy de cerca, o una cartulina blanca mate
        bajo luz difusa homogenea). Toma 10 imagenes ligeramente movidas
        entre si y promediales. Repite por banda.

    Devuelve: mapa normalizado a media 1.0. Se DIVIDE la imagen por el.
    """
    acumulado = None
    for ruta in rutas_uniformes:
        img = leer_banda(ruta) - black_level
        acumulado = img if acumulado is None else acumulado + img
    promedio = acumulado / len(rutas_uniformes)
    promedio = cv2.GaussianBlur(promedio, (0, 0), sigmaX=25)   # suaviza ruido
    return promedio / np.mean(promedio)


def corregir_plano(img_dn, flat_field=None, black_level=BLACK_LEVEL_DEFAULT):
    """Resta nivel de negro y aplica flat field. Devuelve DN corregidos."""
    img = img_dn - black_level
    if flat_field is not None:
        img = img / flat_field
    return np.clip(img, 1e-6, None)


# --------------------------------------------------------------------------
# PASO 1.3 - CO-REGISTRO ENTRE BANDAS
# --------------------------------------------------------------------------

def _mapa_gradiente(img):
    """
    Prepara una imagen para alineamiento inter-banda.

    Las bandas tienen intensidades muy distintas (una hoja es oscura en R y
    brillante en NIR), asi que correlacionar intensidades directamente falla.
    La magnitud del gradiente si es comparable: los BORDES estan en el mismo
    sitio en todas las bandas.

    NOTA SOBRE NaN: los pixeles saturados llegan marcados como NaN (ver
    UMBRAL_SATURACION). Un solo NaN arruina min()/max() de TODA la imagen,
    no solo de ese pixel -- por eso se sustituyen aqui por la mediana,
    UNICAMENTE para este calculo interno de alineacion. El array original
    (con sus NaN reales) sigue intacto y es el que se usa despues para el
    warp de verdad, asi que los pixeles saturados se siguen excluyendo del
    resultado final -- esto solo evita que rompan la busqueda de la
    transformacion geometrica.
    """
    if np.isnan(img).any():
        img = np.where(np.isnan(img), np.nanmedian(img), img)
    norm = (img - img.min()) / (img.max() - img.min() + 1e-9)
    norm = (norm * 255).astype(np.uint8)
    norm = cv2.equalizeHist(norm)
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return (mag / (mag.max() + 1e-9)).astype(np.float32)


def alinear_a_referencia(img_ref, img_mov, roi=None, n_iter=800, eps=1e-7):
    """
    Alinea img_mov sobre img_ref con ECC y modelo de homografia.

    Homografia (no solo traslacion) porque a 2-3 m de distancia el paralaje
    entre las cuatro camaras produce ademas un cambio de escala y de
    perspectiva pequeno pero real.

    IMPORTANTE: la homografia asume que la escena es aproximadamente plana.
    En tu montaje eso significa que las hojas que quieras medir deben estar
    a profundidades similares. Si la planta es muy tridimensional, alinea
    bien el plano de la hoja de interes y descarta el resto de la imagen.

    roi : (x, y, w, h) opcional. Restringe el CALCULO de la transformacion
        a esta sub-region (el resultado se aplica luego a la imagen
        COMPLETA, no solo al recorte).

        Por que hace falta: si el fondo tiene mas textura/contraste que
        las hojas (fondo con patron de tela vs. hoja lisa) Y ademas esta
        a una profundidad distinta de la planta, el optimizador de ECC
        tiende a "gastar" el ajuste en alinear bien el fondo -- que
        domina la señal de gradiente -- y sacrifica precision justo
        donde importa: dentro de la hoja. Confirmado en tus datos: las
        tomas con ECC bajo mostraron el patron invertido (hojas con
        CI_RE cercano a 0, fondo con CI_RE alto), consistente con RE
        mal alineada especificamente sobre la planta.
        Restringir el calculo a una ROI centrada en la planta fuerza al
        algoritmo a optimizar por la zona que de verdad importa.

    Devuelve: (imagen_alineada, matriz_warp, coef_correlacion)
    """
    if roi is not None:
        x, y, w_roi, h_roi = roi
        ref_calculo = img_ref[y:y + h_roi, x:x + w_roi]
        mov_calculo = img_mov[y:y + h_roi, x:x + w_roi]
    else:
        x, y = 0, 0
        ref_calculo, mov_calculo = img_ref, img_mov

    ref_g = _mapa_gradiente(ref_calculo)
    mov_g = _mapa_gradiente(mov_calculo)
    warp = np.eye(3, dtype=np.float32)
    criterio = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n_iter, eps)
    cc, warp_local = cv2.findTransformECC(
        ref_g, mov_g, warp, cv2.MOTION_HOMOGRAPHY, criterio, None, 5
    )

    if roi is not None:
        # la matriz se calculo en coordenadas LOCALES del recorte (origen
        # en la esquina del ROI, no de la imagen completa) -- hay que
        # trasladarla a coordenadas de la imagen completa antes de
        # aplicarla, o el resultado queda desplazado en (x, y).
        T = np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float32)
        T_inv = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=np.float32)
        warp_full = T @ warp_local @ T_inv
    else:
        warp_full = warp_local

    h, w = img_ref.shape
    alineada = cv2.warpPerspective(
        img_mov, warp_full, (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan,
    )
    return alineada, warp_full, cc


# --------------------------------------------------------------------------
# PASO 1.4 - CONVERSION A REFLECTANCIA CON PANEL EN ENCUADRE
# --------------------------------------------------------------------------

def seleccionar_roi_panel(img_para_mostrar):
    """
    Abre una ventana para que marques con el raton el rectangulo del panel.
    Devuelve (x, y, w, h). Usa un recorte del CENTRO del panel, sin bordes
    ni sombras propias.
    """
    vis = img_para_mostrar.copy()
    vis = (vis - np.nanmin(vis)) / (np.nanmax(vis) - np.nanmin(vis) + 1e-9)
    vis = (vis * 255).astype(np.uint8)
    roi = cv2.selectROI("Marca el panel y pulsa ENTER", vis, showCrosshair=True)
    cv2.destroyAllWindows()
    return roi


def dn_a_reflectancia(dn_corregido, roi_panel, rho_panel):
    """
    Metodo de la linea empirica de un punto.

        rho_objetivo = rho_panel * DN_objetivo / DN_panel

    Valido porque panel y objetivo comparten la misma toma: exposicion,
    ganancia e irradiancia son identicas y se cancelan en el cociente.

    Si usas DOS paneles (uno oscuro y uno claro), sustituye esto por una
    regresion lineal de dos puntos: rho = m * DN + b. El termino b captura
    la luz parasita, que en interiores no es despreciable.
    """
    x, y, w, h = roi_panel
    dn_panel = np.median(dn_corregido[y:y + h, x:x + w])
    if dn_panel <= 0:
        raise ValueError("DN del panel <= 0: revisa el nivel de negro o la ROI")
    return dn_corregido * (rho_panel / dn_panel)


def dn_a_pseudo_reflectancia(dn_corregido, exposicion=None, irradiancia=None):
    """
    Alternativa para cuando NO tienes panel de calibracion en la escena.

    Sin panel no se puede obtener un factor de reflectancia ABSOLUTO
    (0-1, fisicamente comparable con cualquier otro sensor o estudio).
    Lo que si se puede obtener es un valor PROPORCIONAL a la reflectancia,
    suficiente para calcular indices tipo razon (CI_RE, NDRE, etc.),
    siempre que controles estas dos fuentes de error, ninguna de las
    cuales requiere panel:

    1. EXPOSICION (parametro 'exposicion'). Las 4 camaras del M3M pueden
       auto-exponer de forma independiente. Si ISO o tiempo de obturacion
       difieren entre bandas de una misma toma, esa diferencia de ganancia
       se cuela en el indice como si fuera senal real de la hoja.
       Lee ISO y ExposureTime con volcar_metadatos() y normaliza:
           DN_normalizado = DN / (ISO * tiempo_obturacion_segundos)

    2. IRRADIANCIA (parametro 'irradiancia'). Si tus metadatos XMP tienen
       un valor de 'Irradiance' o 'SunSensor' (sensor de luz solar
       integrado del M3M, revisalo con volcar_metadatos()), dividir por
       ese valor compensa cambios de luz AMBIENTE entre tomas y entre
       visitas. Esto es lo que DJI Terra / ODM llaman calibracion
       'camera+sun'. No da reflectancia absoluta, pero es sustancialmente
       mejor que nada para comparar entre visitas.

    Sin NINGUNA de las dos correcciones, el resultado solo es comparable
    DENTRO de una misma toma (zona iluminada vs. sombreada de la misma
    hoja) o entre tomas consecutivas bajo cielo estable. No lo uses para
    comparar entre visitas distintas sin al menos la correccion de
    irradiancia, o cualquier tendencia temporal que veas puede ser
    iluminacion, no fisiologia de la planta.
    """
    img = dn_corregido.astype(np.float64)
    if exposicion is not None:
        img = img / exposicion
    if irradiancia is not None:
        img = img / irradiancia
    return img


# --------------------------------------------------------------------------
# PASO 1.5 - ORQUESTADOR
# --------------------------------------------------------------------------

def procesar_toma(carpeta, prefijo, flat_fields=None, salida=None,
                  modo="sin_panel", roi_panel=None):
    """
    Procesa las 4 bandas de UNA toma y devuelve el cubo de reflectancia
    (o pseudo-reflectancia, segun el modo).

    Parametros
    ----------
    carpeta  : Path a la carpeta con los TIFF
    prefijo  : parte comun del nombre, p.ej. "DJI_20260706123639_0002_MS"
    flat_fields : dict {banda: array} o None
    salida   : Path del .npy de salida, o None
    modo     : "sin_panel" (por defecto, tu caso actual) o "panel".
        "sin_panel": normaliza cada banda por su propia ganancia/tiempo
            de exposicion (XMP SensorGain, ExposureTime) y luego por su
            Irradiance -- exactamente lo que valida el analisis de tus
            24 tomas: la iluminacion SI cambia sustancialmente entre
            visitas (hasta 4x), pero es estable dentro de una misma
            sesion (~8% de variacion entre tus 8 plantas de la Mision 1).
            Da reflectancia RELATIVA, valida para comparar entre visitas,
            no reflectancia fisica absoluta.
        "panel": el metodo original con panel de calibracion en encuadre.
            Usalo desde el momento en que empieces a llevar panel al campo.
    roi_panel : (x, y, w, h), solo se usa si modo="panel".

    Devuelve
    --------
    cubo : ndarray (H, W, 4) de reflectancia (o pseudo-reflectancia),
           orden [G, R, RE, NIR]
    """
    carpeta = Path(carpeta)
    crudas = {}
    for banda in BANDAS:
        ruta = carpeta / f"{prefijo}_{banda}.TIF"
        ff = flat_fields.get(banda) if flat_fields else None
        dn_crudo = leer_banda(ruta)

        saturados = dn_crudo >= UMBRAL_SATURACION
        if saturados.any():
            pct = 100 * saturados.sum() / saturados.size
            print(f"  AVISO: {banda} tiene {saturados.sum():,} pixeles "
                  f"saturados ({pct:.2f}%) -- se excluyen (NaN)")

        corregida = corregir_plano(dn_crudo, ff)
        corregida[saturados] = np.nan
        crudas[banda] = corregida

    # Co-registro: todas las bandas se llevan al marco de la referencia.
    ref = crudas[BANDA_REFERENCIA]

    # roi_alineacion: por defecto, se calcula la transformacion SOLO sobre
    # el 60% central de la imagen (descarta 20% de margen por lado), para
    # que el fondo -- que suele tener mas textura y estar a otra
    # profundidad que la planta -- no domine el ajuste a costa de la
    # precision dentro de la hoja. La transformacion resultante se aplica
    # despues a la imagen completa igual, esto solo cambia DONDE se mide
    # el error a minimizar.
    h_img, w_img = ref.shape
    margen = 0.20
    roi_alineacion = (
        int(w_img * margen), int(h_img * margen),
        int(w_img * (1 - 2 * margen)), int(h_img * (1 - 2 * margen)),
    )

    alineadas = {BANDA_REFERENCIA: ref}
    for banda in BANDAS:
        if banda == BANDA_REFERENCIA:
            continue
        img, _, cc = alinear_a_referencia(ref, crudas[banda], roi=roi_alineacion)
        print(f"  {banda:3s} -> {BANDA_REFERENCIA}: correlacion ECC = {cc:.4f} "
              f"(calculada sobre ROI central)")
        if cc < 0.5:
            print(f"  AVISO: alineamiento pobre en {banda}. Revisa manualmente.")
        alineadas[banda] = img

    if modo == "panel":
        if roi_panel is None:
            roi = seleccionar_roi_panel(alineadas[BANDA_REFERENCIA])
        else:
            roi = roi_panel
        print(f"  ROI panel = {roi}")
        cubo = np.dstack([
            dn_a_reflectancia(alineadas[b], roi, RHO_PANEL[b]) for b in BANDAS
        ])

    elif modo == "sin_panel":
        capas = []
        for b in BANDAS:
            ruta_banda = carpeta / f"{prefijo}_{b}.TIF"
            gain, exp_us = leer_parametros_camara(ruta_banda)
            irr = leer_irradiancia(ruta_banda)
            if gain is None or irr is None:
                raise ValueError(
                    f"Faltan metadatos de exposicion/irradiancia en {ruta_banda}. "
                    "Revisa con volcar_metadatos()."
                )
            capas.append(dn_a_pseudo_reflectancia(
                alineadas[b], exposicion=gain * exp_us, irradiancia=irr
            ))
            print(f"  {b:3s}: gain={gain:.3f}  exposicion_us={exp_us:.0f}  "
                  f"irradiancia={irr:.2f}")
        cubo = np.dstack(capas)

    else:
        raise ValueError(f"modo desconocido: '{modo}' (usa 'panel' o 'sin_panel')")

    if salida:
        np.save(str(salida), cubo)
        print(f"  guardado: {salida}")
    return cubo


if __name__ == "__main__":
    # ---- Uso tipico ----
    # 1) Inspecciona los metadatos una vez:
    # volcar_metadatos("datos/DJI_..._MS_NIR.TIF")
    #
    # 2) Construye los flat fields (una vez por sesion/configuracion):
    # ff = {b: construir_flat_field(sorted(Path("flat").glob(f"*_{b}.TIF")))
    #       for b in BANDAS}
    # np.savez("flat_fields.npz", **ff)
    #
    # 3) Procesa cada toma:
    # ff = dict(np.load("flat_fields.npz"))
    # cubo = procesar_toma("datos", "DJI_20260803120000_0012_MS",
    #                      flat_fields=ff, salida="cubos/toma_0012.npy")
    pass
