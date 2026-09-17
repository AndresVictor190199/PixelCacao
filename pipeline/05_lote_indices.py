"""
05_lote_indices.py
===================
Procesa TODAS las tomas de una campana (8 plantas x 3 visitas = 24 --
Mision 4 no se procesa, ver CLAUDE.md) y produce:
    - un mapa por toma de CI_RE, GNDVI y NDVI (para inspeccion visual / QA)
    - una fila resumen por toma en un CSV maestro

ESTRUCTURA DE CARPETAS QUE ASUME ESTE SCRIPT
----------------------------------------------
    datos/
      planta_01/
        visita_2026-07-06/
            DJI_..._MS_G.TIF
            DJI_..._MS_R.TIF
            DJI_..._MS_RE.TIF
            DJI_..._MS_NIR.TIF
            DJI_..._D.JPG          (RGB, opcional, solo para verificar)
        visita_2026-07-14/
        visita_2026-07-20/
      planta_02/
        ...
      ...
      planta_08/

Por que organizar asi y no dejar que el script adivine que foto es que
planta: el nombre de archivo del M3M (numero de secuencia DJI) no dice
nada sobre cual planta fotografiaste. Con solo 24 tomas, clasificarlas a
mano en carpetas (mirando el JPG _D de cada una) es mas rapido y mucho
mas confiable que programar una heuristica. Hazlo una vez al bajar los
datos de la tarjeta SD.

Requisitos: los mismos que los scripts 01 y 02.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# CARGA DE LOS SCRIPTS 01 Y 02 SIN RENOMBRARLOS
# --------------------------------------------------------------------------
# Python no puede "import 01_preprocesamiento" porque un nombre de modulo
# no puede empezar con un digito. Se cargan por ruta de archivo en su lugar.

def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

BASE = Path(__file__).parent
prep = _importar(BASE / "01_preprocesamiento.py", "prep")
seg  = _importar(BASE / "02_mascara_e_indices.py", "seg")
mr   = _importar(BASE / "11_mascara_rgb.py", "mr")
rutas = _importar(BASE / "rutas.py", "rutas")


# --------------------------------------------------------------------------
# PASO 5.1 - DESCUBRIR TOMAS DENTRO DE UNA CARPETA
# --------------------------------------------------------------------------

def encontrar_prefijo(carpeta):
    """
    Busca en 'carpeta' los 4 archivos _G/_R/_RE/_NIR.TIF que comparten
    prefijo y devuelve ese prefijo. Falla ruidosamente si falta una banda
    o si hay mas de una toma en la misma carpeta (no deberia haberla, con
    la estructura de 1 toma por carpeta de visita).
    """
    carpeta = Path(carpeta)
    candidatos = sorted(carpeta.glob("*_MS_NIR.TIF"))
    if len(candidatos) == 0:
        raise FileNotFoundError(f"No se encontro *_MS_NIR.TIF en {carpeta}")
    if len(candidatos) > 1:
        raise ValueError(
            f"Hay {len(candidatos)} tomas en {carpeta}, se esperaba 1. "
            "Revisa que cada carpeta de visita tenga una sola captura."
        )
    prefijo = candidatos[0].name.replace("_MS_NIR.TIF", "_MS")
    for banda in prep.BANDAS:
        if not (carpeta / f"{prefijo}_{banda}.TIF").exists():
            raise FileNotFoundError(f"Falta la banda {banda} en {carpeta}")
    return prefijo


def listar_tomas(carpeta_datos):
    """
    Recorre datos/planta_XX/visita_YYYY-MM-DD/ y devuelve una lista de
    dicts {planta, visita, carpeta, prefijo}, uno por toma encontrada.
    """
    carpeta_datos = Path(carpeta_datos)
    tomas = []
    for carpeta_planta in sorted(carpeta_datos.glob("planta_*")):
        planta = carpeta_planta.name
        for carpeta_visita in sorted(carpeta_planta.glob("visita_*")):
            visita = carpeta_visita.name.replace("visita_", "")
            try:
                prefijo = encontrar_prefijo(carpeta_visita)
            except (FileNotFoundError, ValueError) as e:
                print(f"  SALTADA {carpeta_visita}: {e}")
                continue
            tomas.append({
                "planta": planta, "visita": visita,
                "carpeta": carpeta_visita, "prefijo": prefijo,
            })
    print(f"Tomas encontradas: {len(tomas)}")
    return tomas


# --------------------------------------------------------------------------
# PASO 5.2 - PROCESAR UNA TOMA (preprocesamiento + indices + mascara)
# --------------------------------------------------------------------------

def procesar_una_toma(toma, flat_fields, metodo_mascara=None, reusar_cubo=True):
    """
    Ejecuta el pipeline completo sobre una toma, en modo sin_panel
    (reflectancia relativa corregida por ganancia + irradiancia, sin
    conversion a unidades fisicas absolutas -- ver decision metodologica
    de reportar CI_RE como indice relativo):
        01_preprocesamiento -> cubo de pseudo-reflectancia co-registrado
        02_indices           -> mapas de indices
        mascara               -> pixeles validos de hoja (ver metodo_mascara)

    metodo_mascara : "espectral" (default), "exg" o "sam2"
        Como se construye la mascara de hoja valida. Las tres formas se
        compararon en el script 12 contra una referencia de color
        independiente (`salidas/evaluacion_mascaras.csv`, ver CLAUDE.md
        "Quinta ronda") ANTES de tocar esta funcion:
          - "espectral": seg.mascara_hoja() sobre el cubo MS -- el metodo
            original. Incluye en promedio 11.2% de lona en la mascara
            (hasta 27.8% en el peor caso).
          - "exg": mr.mascara_desde_rgb() con exceso de verde sobre la foto
            RGB, transferido al cubo MS por homografia. RECOMENDADO por la
            comparativa: ~0% de lona incluida.
          - "sam2": igual pero segmentando con SAM2 en vez de ExG. Rellena
            los huecos entre hojas con maceta/tierra/sombra (3.8% de
            contaminacion medida) -- disponible en el framework pero NO
            recomendado para calcular indices foliares (ver docstring de
            mr.segmentar_rgb_sam2).
        El default sale de `rutas.METODO_POR_DEFECTO` (hoy "exg", el metodo
        elegido para este experimento). Los resultados historicos con la
        mascara espectral siguen intactos en `salidas/espectral/`.

    reusar_cubo : bool
        Si ya existe el cubo de esa toma en salidas/cubos/, lo carga en
        vez de repetir preprocesamiento + co-registro (lo mas lento del
        pipeline). El cubo de reflectancia NO depende del metodo de
        mascara, asi que probar "exg"/"sam2" sobre tomas ya procesadas no
        necesita volver a tocar los TIFF crudos.

    Guarda (rutas resueltas por rutas.py -- el metodo es una CARPETA, no un
    sufijo, asi que un metodo nunca pisa los resultados de otro):
        salidas/cubos/<planta>_<visita>_cubo.npy      el cubo de reflectancia,
                                                      COMPARTIDO entre metodos
        salidas/<metodo>/mapas/..._<IND>.png          mapa falso color de QA
        salidas/<metodo>/pixeles/..._<IND>_px.npy     pixeles validos de IND
                                                      dentro de la mascara,
                                                      para CI_RE, GNDVI, NDVI

    Devuelve un dict con el resumen (mediana, dispersion, n_pixeles) de
    CADA indice, mas `pct_RE_saturado_en_mascara` y `CI_RE_confiable`
    (ver mas abajo), listo para una fila del CSV maestro.
    """
    metodo_mascara = metodo_mascara or rutas.METODO_POR_DEFECTO
    planta, visita = toma["planta"], toma["visita"]
    nombre_base = f"{planta}_{visita}"
    print(f"\n=== {nombre_base}  (mascara: {metodo_mascara}) ===")

    ruta_cubo = rutas.cubo(planta, visita)
    if reusar_cubo and ruta_cubo.exists():
        cubo = np.load(ruta_cubo)
    else:
        cubo = prep.procesar_toma(
            toma["carpeta"], toma["prefijo"],
            flat_fields=flat_fields, modo="sin_panel",
        )
        np.save(ruta_cubo, cubo)

    indices = seg.calcular_indices(cubo)

    info_mascara = {}
    if metodo_mascara == "espectral":
        mascara = seg.mascara_hoja(cubo)
    else:
        mascara, info_mascara = mr.mascara_desde_rgb(
            toma["carpeta"], toma["prefijo"], cubo, metodo=metodo_mascara)

    for nombre_ind in ["CI_RE", "GNDVI", "NDVI"]:
        px_validos = indices[nombre_ind][mascara]
        px_validos = px_validos[np.isfinite(px_validos)]
        np.save(rutas.px(planta, visita, nombre_ind, metodo_mascara), px_validos)

    # mapas de QA en falso color: verde = alto, rojo = bajo, gris = fuera
    # de mascara. Uno por indice principal, para poder cruzar visualmente
    # que hoja quedo fuera de la mascara (blanco) contra que hoja quedo
    # sin colorear DENTRO de la mascara por tener RE saturada (blanco
    # tambien, pero solo en el mapa de CI_RE -- NDVI y GNDVI no dependen
    # de RE, asi que ahi blanco significa "fuera de mascara" sin
    # ambiguedad).
    for nombre_ind in ["CI_RE", "GNDVI", "NDVI"]:
        titulo = (nombre_base if metodo_mascara == "espectral"
                 else f"{nombre_base} ({metodo_mascara})")
        _guardar_mapa_qa(indices[nombre_ind], mascara,
                         rutas.mapa(planta, visita, nombre_ind, metodo_mascara),
                         titulo=titulo, nombre_ind=nombre_ind)

    # % de la mascara final donde RE esta saturada (NaN) -- ver Problema B
    # en CLAUDE.md. CI_RE = NIR/RE - 1 depende enteramente de RE, asi que
    # cuando gran parte de la mascara satura en RE, la mediana de CI_RE se
    # calcula sobre una muestra chica y sesgada de los pocos pixeles que
    # sobrevivieron sin saturar (confirmado con planta_06/planta_08,
    # Mision 3: seguian elevadas en CI_RE con la mascara ya limpia de
    # fondo, pero GNDVI -- que no usa RE -- no mostraba nada raro). No se
    # descarta la toma automaticamente; se marca para que decidas caso por
    # caso si CI_RE es confiable ahi, sin tener que revisarlo a mano cada
    # vez.
    re_banda = cubo[..., seg.IDX["RE"]]
    n_mascara = int(mascara.sum())
    pct_re_saturado = (
        100 * np.isnan(re_banda)[mascara].sum() / n_mascara if n_mascara else np.nan
    )

    fila = {"planta": toma["planta"], "visita": toma["visita"],
            "metodo_mascara": metodo_mascara,
            "n_pixeles_validos": n_mascara,
            "pct_RE_saturado_en_mascara": float(pct_re_saturado),
            "CI_RE_confiable": bool(pct_re_saturado <= 20)}
    if info_mascara:
        fila["mascara_inliers_registro"] = info_mascara.get("inliers")
        fila["mascara_score_sam2"] = info_mascara.get("score_sam")
    for nombre_ind, mapa in indices.items():
        v = mapa[mascara]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            fila[f"{nombre_ind}_mediana"] = np.nan
            fila[f"{nombre_ind}_iqr"] = np.nan
            continue
        fila[f"{nombre_ind}_mediana"] = float(np.median(v))
        fila[f"{nombre_ind}_iqr"] = float(
            np.percentile(v, 75) - np.percentile(v, 25)
        )
    return fila


def _guardar_mapa_qa(mapa_indice, mascara, ruta_salida, titulo, nombre_ind="CI_RE"):
    """Guarda una imagen PNG del indice, solo dentro de la mascara."""
    vis = np.where(mascara, mapa_indice, np.nan)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(vis, cmap="RdYlGn")
    ax.set_title(f"{nombre_ind} - {titulo}")
    ax.axis("off")
    fig.colorbar(im, ax=ax, label=nombre_ind, shrink=0.8)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# PASO 5.3 - ORQUESTADOR DEL LOTE COMPLETO
# --------------------------------------------------------------------------

def procesar_lote(carpeta_datos=None, carpeta_flat_fields=None,
                  metodo_mascara=None):
    """
    Procesa las 24 (o las que haya) tomas y escribe el CSV maestro.
    Modo sin_panel: indice relativo, no reflectancia absoluta -- coherente
    con la decision de reportar CI_RE sin convertir a clorofila calibrada.

    Parametros
    ----------
    carpeta_datos : Path a datos/ (ver estructura al inicio del archivo)
    carpeta_flat_fields : Path al .npz generado con construir_flat_field()
                          para cada banda, o None para omitir la
                          correccion de vineteo. Si no capturaste fotos
                          de referencia (superficie uniforme) para esto,
                          usa None -- el resultado sigue siendo valido
                          para una comparacion preliminar, solo con un
                          poco mas de ruido hacia los bordes de la imagen.
    metodo_mascara : "exg" (default, ver rutas.METODO_POR_DEFECTO),
                     "espectral" o "sam2". Ver el docstring de
                     procesar_una_toma() para el detalle de cada uno y los
                     numeros de la comparativa (script 12). Cada metodo
                     escribe en su propia carpeta `salidas/<metodo>/`, asi
                     que correr uno nunca pisa los resultados de otro.
    """
    metodo_mascara = metodo_mascara or rutas.METODO_POR_DEFECTO
    carpeta_datos = Path(carpeta_datos or rutas.DATOS)

    if carpeta_flat_fields is not None:
        flat_fields = dict(np.load(str(carpeta_flat_fields)))
    else:
        flat_fields = None
        print("AVISO: procesando sin correccion de vineteo (flat field=None).")

    if metodo_mascara == "sam2":
        print("AVISO: SAM2 segmenta el OBJETO planta y rellena los huecos entre "
              "hojas con maceta, tierra y sombra (3.8 % de fondo incorporado, "
              "script 12). Sirve para area de dosel o crecimiento, NO para "
              "promediar indices foliares -- para eso usa 'exg'.")

    tomas = listar_tomas(carpeta_datos)
    filas = []
    for toma in tomas:
        try:
            fila = procesar_una_toma(toma, flat_fields,
                                     metodo_mascara=metodo_mascara)
            filas.append(fila)
        except Exception as e:
            print(f"  ERROR procesando {toma['planta']} {toma['visita']}: {e}")

    df = pd.DataFrame(filas).sort_values(["planta", "visita"])
    ruta_csv = rutas.tabla("indices_maestro", metodo_mascara)
    df.to_csv(ruta_csv, index=False)
    print(f"\nCSV maestro: {ruta_csv}  ({len(df)} filas)")
    return df


# --------------------------------------------------------------------------
# PASO 5.4 - INSPECCION RAPIDA: EVOLUCION TEMPORAL POR PLANTA
# --------------------------------------------------------------------------

def graficar_series_temporales(df, indice="GNDVI_mediana", salida=None):
    """
    Una linea por planta a lo largo de las 4 visitas. Sirve como primer
    vistazo de calidad de los datos antes de pensar en clorofila o cadmio:
    si una planta se desvia bruscamente de las demas en una sola visita,
    sospecha primero de la captura (nubosidad, panel mal encuadrado,
    desenfoque) antes que de un cambio fisiologico real.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for planta, grupo in df.groupby("planta"):
        grupo = grupo.sort_values("visita")
        ax.plot(grupo["visita"], grupo[indice], marker="o", label=planta)
    ax.set_xlabel("Visita")
    ax.set_ylabel(indice)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    if salida:
        fig.savefig(salida, dpi=200)
    return fig


def graficar_heatmap(df, indice="GNDVI_mediana", salida=None):
    """
    Mapa de calor planta x visita: filas = plantas, columnas = visitas,
    color = mediana del indice de esa toma. Es la figura resumen mas
    compacta para el paper -- de un vistazo se ve que plantas estan
    sistematicamente mas bajas y si hay una tendencia temporal compartida
    a todas (que apuntaria a clima/iluminacion, no a cadmio especifico
    de una planta).

    Se anota el valor numerico en cada celda ademas del color, para que
    la figura funcione tambien impresa en blanco y negro.

    16a ronda: 4 decimales (con 2, GNDVI 0.4715 y 0.4721 salian ambos 0.47),
    escala SECUENCIAL de un tono ajustada al rango real de los datos, y color
    de texto elegido por la luminancia de la celda. Antes era `RdYlGn` -- ver
    `paleta.py` para por que eso estaba mal.
    """
    paleta = _importar(BASE / "paleta.py", "paleta")

    tabla = df.pivot(index="planta", columns="visita", values=indice)
    tabla = tabla.sort_index()

    fig, ax = plt.subplots(figsize=(1.6 * len(tabla.columns) + 2.4,
                                    0.55 * len(tabla) + 1.5))
    vmin, vmax = np.nanmin(tabla.values), np.nanmax(tabla.values)
    im = ax.pcolormesh(tabla.values, cmap=paleta.SECUENCIAL, vmin=vmin, vmax=vmax,
                       edgecolors=paleta.SUPERFICIE, linewidth=1.5)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(tabla.columns)) + 0.5)
    ax.set_xticklabels(tabla.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(tabla.index)) + 0.5)
    ax.set_yticklabels(tabla.index)

    # anotar cada celda con su valor numerico -- imprescindible para que
    # la figura no dependa solo del color
    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            val = tabla.values[i, j]
            if np.isnan(val):
                continue
            rgba = paleta.SECUENCIAL((val - vmin) / (vmax - vmin + 1e-12))
            ax.text(j + 0.5, i + 0.5, f"{val:.4f}", ha="center", va="center",
                    color=paleta.color_texto(rgba), fontsize=8)

    cb = fig.colorbar(im, ax=ax, label=indice, shrink=0.8)
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    ax.set_title(f"{indice} por planta y visita")
    fig.tight_layout()
    if salida:
        fig.savefig(salida, dpi=200)
    return fig


def guardar_overlay_alineacion(cubo, ruta_salida, banda_a="NIR", banda_b="RE"):
    """
    Diagnostico VISUAL del co-registro -- mas confiable que mirar solo el
    numero de correlacion ECC, porque un ECC bajo puede deberse a textura
    repetitiva o a profundidad variable de una planta 3D, no siempre a un
    desalineamiento real que contamine el indice.

    Superpone banda_a en el canal ROJO y banda_b en CIAN (verde+azul).
    Como leerlo:
        - Bordes de hoja que se ven GRISES/BLANCOS -> bien alineadas.
        - Bordes con un "fleco" de color ROJO o CIAN pegado -> hay un
          corrimiento real entre esas dos bandas en esa zona. Eso es lo
          que de verdad te dice si conviene preocuparte o no.

    Uso tipico -- sobre un cubo ya guardado, sin reprocesar nada:
        cubo = np.load("salidas/planta_01_2026-07-20_cubo.npy")
        guardar_overlay_alineacion(cubo, "salidas/check_alineacion.png")
    """
    def normalizar(x):
        lo, hi = np.nanpercentile(x, [1, 99])
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    a = normalizar(cubo[..., prep.BANDAS.index(banda_a)])
    b = normalizar(cubo[..., prep.BANDAS.index(banda_b)])
    rgb = np.dstack([a, b, b])  # rojo = banda_a, cian = banda_b
    plt.imsave(str(ruta_salida), rgb)
    print(f"Guardado: {ruta_salida}  (rojo={banda_a}, cian={banda_b})")


def graficar_boxplot_distribucion(df, indice="GNDVI", salida=None,
                                  metodo_mascara=None):
    """
    Boxplot de TODOS los pixeles de `indice` de cada toma, agrupados por
    planta y coloreados por visita. A diferencia del heatmap (que solo
    muestra la mediana), esto muestra la dispersion real dentro de cada
    foto -- util para juzgar si una diferencia entre plantas es clara
    (cajas separadas) o ilusoria (cajas muy solapadas).

    IMPORTANTE: esta dispersion es heterogeneidad DENTRO de una imagen
    (variacion del dosel, no repeticion estadistica independiente). No
    la uses para calcular significancia estadistica entre plantas -- para
    eso, la unidad de analisis correcta son las 4 medianas por planta
    (una por visita), no los miles de pixeles de cada foto.

    Requiere que procesar_una_toma() haya guardado los archivos
    <planta>_<visita>_[<metodo>_]<indice>_px.npy (lo hace por defecto para
    CI_RE, GNDVI y NDVI). `metodo_mascara` debe coincidir con el que se usо
    para generar esos archivos, o no los va a encontrar.
    """
    metodo_mascara = metodo_mascara or rutas.METODO_POR_DEFECTO
    plantas = sorted(df["planta"].unique())
    visitas = sorted(df["visita"].unique())
    colores = plt.cm.viridis(np.linspace(0, 1, len(visitas)))

    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(plantas)), 5))
    ancho = 0.8 / len(visitas)

    for j, visita in enumerate(visitas):
        datos, posiciones = [], []
        for i, planta in enumerate(plantas):
            ruta_px = rutas.px(planta, visita, indice, metodo_mascara)
            if not ruta_px.exists():
                continue
            datos.append(np.load(ruta_px))
            posiciones.append(i + (j - len(visitas) / 2) * ancho + ancho / 2)
        if not datos:
            continue
        bp = ax.boxplot(datos, positions=posiciones, widths=ancho * 0.9,
                        patch_artist=True, showfliers=False)
        for caja in bp["boxes"]:
            caja.set_facecolor(colores[j])
            caja.set_alpha(0.7)
        bp["boxes"][0].set_label(visita)  # una entrada de leyenda por visita

    ax.set_xticks(range(len(plantas)))
    ax.set_xticklabels(plantas, rotation=45, ha="right")
    ax.set_ylabel(f"{indice} (distribución de píxeles válidos)")
    ax.legend(title="Visita", fontsize=8, frameon=False)
    fig.tight_layout()
    if salida:
        fig.savefig(salida, dpi=200)
    return fig


if __name__ == "__main__":
    # ---- USO ----
    #
    # 1) Una sola vez: construir los flat fields (ver script 01) y
    #    guardarlos en 'flat_fields.npz'.
    #
    # 2) Procesar todo el lote (modo sin_panel: indice relativo,
    #    ganancia + irradiancia leidas de cada TIFF automaticamente,
    #    sin necesidad de marcar ningun panel):
    # df = procesar_lote(
    #     carpeta_datos="datos",
    #     carpeta_flat_fields="flat_fields.npz",
    # )
    #
    # 3) Vistazo rapido (GNDVI es el indice principal, ver CLAUDE.md):
    # graficar_series_temporales(df, salida="salidas/serie_GNDVI.png")
    # graficar_heatmap(df, salida="salidas/heatmap_GNDVI.png")
    # graficar_boxplot_distribucion(df,
    #                               salida="salidas/boxplot_GNDVI.png")
    #
    # En la practica no se usa este bloque -- ejecutar_pipeline.py hace
    # todo esto (para CI_RE, GNDVI y NDVI) con un solo comando.
    pass
