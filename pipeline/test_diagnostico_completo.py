"""
test_diagnostico_completo.py
=============================
Diagnostico puntual sobre UNA toma: saturacion por banda + comparacion
plastico-vs-hoja. Responde a la vez el Problema A (fondo colandose en la
mascara de vegetacion) y el Problema B (perdida de hoja por saturacion en
RE) descritos en CLAUDE.md, con numeros reales en vez de conjeturas.

No hay GUI de marcado de ROI en este flujo (cv2.selectROI abre una ventana
interactiva que no se puede operar desde aqui), asi que el uso es en DOS
pasadas:

  PASADA 1 -- reconocimiento. Deja ROI_FONDO y ROI_HOJA en None mas abajo
    y corre el script. Genera:
      - stats de saturacion por banda (DN crudo, igual que test_saturacion.py)
      - la mascara automatica de mascara_hoja() (umbrales Otsu, % valido)
      - <toma>_grid.png en salidas_diagnostico/: falso color NIR-RE-R con
        cuadricula de pixeles etiquetada, para leer a ojo las coordenadas
        de un rectangulo de SOLO fondo y uno de SOLO hoja sana.

  PASADA 2 -- comparacion. Con las coordenadas leidas de la cuadricula,
    completa ROI_FONDO=(x,y,w,h) y ROI_HOJA=(x,y,w,h) mas abajo y vuelve a
    correr. Llama a diagnostico_reflectancia_roi() (script 02) sobre cada
    ROI e imprime NDVI/GNDVI/CI_RE lado a lado -- esos numeros son los que
    dicen si el doble criterio de mascara_hoja() ya alcanza o hay que
    subir el umbral a mano.

Ajusta CARPETA_TOMA, ROI_FONDO y ROI_HOJA en la seccion final.
"""

import importlib.util
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = Path(__file__).parent
prep = _importar(BASE / "01_preprocesamiento.py", "prep")
seg = _importar(BASE / "02_mascara_e_indices.py", "seg")
lote = _importar(BASE / "05_lote_indices.py", "lote")


# --------------------------------------------------------------------------
# PASO A - SATURACION POR BANDA (DN crudo, antes de cualquier correccion)
# --------------------------------------------------------------------------

def reporte_saturacion(carpeta, prefijo):
    """
    Igual que test_saturacion.py, pero reportando tambien qué fraccion cae
    DENTRO de la region central (60%) que usa alinear_a_referencia() para
    calcular la homografia -- la saturacion en el margen no afecta el
    co-registro, la del centro si.
    """
    print("--- Saturacion por banda (DN crudo, encuadre completo) ---")
    for banda in prep.BANDAS:
        ruta = carpeta / f"{prefijo}_{banda}.TIF"
        img = tifffile.imread(str(ruta))
        saturados = img >= prep.UMBRAL_SATURACION
        pct = 100 * saturados.sum() / img.size

        h, w = img.shape
        m = 0.20
        centro = saturados[int(h * m):int(h * (1 - m)), int(w * m):int(w * (1 - m))]
        pct_centro = 100 * centro.sum() / centro.size

        print(f"  {banda:3s}: max={int(img.max()):6d}  "
              f"p99.9={np.percentile(img, 99.9):8.0f}  "
              f"saturados={saturados.sum():8d} ({pct:.2f}% encuadre completo, "
              f"{pct_centro:.2f}% en el 60% central)")


# --------------------------------------------------------------------------
# PASO B - PREVIEW CON CUADRICULA (para leer ROIs a ojo, sin GUI)
# --------------------------------------------------------------------------

def guardar_preview_grid(cubo, ruta_salida, paso=200):
    """
    Falso color NIR-RE-R (vegetacion sana sale roja/naranja intensa, la
    mayoria de fondos no vegetales salen apagados) con cuadricula de
    pixeles etiquetada cada `paso` px, para poder leer a ojo un rectangulo
    (x, y, w, h) de SOLO fondo y uno de SOLO hoja sin abrir una ventana
    interactiva.
    """
    def normalizar(x):
        lo, hi = np.nanpercentile(x, [2, 98])
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    r = normalizar(cubo[..., prep.BANDAS.index("NIR")])
    g = normalizar(cubo[..., prep.BANDAS.index("RE")])
    b = normalizar(cubo[..., prep.BANDAS.index("R")])
    rgb = np.nan_to_num(np.dstack([r, g, b]), nan=0.0)

    h, w = cubo.shape[:2]
    fig, ax = plt.subplots(figsize=(w / 120, h / 120), dpi=120)
    ax.imshow(rgb)
    ax.set_xticks(np.arange(0, w, paso))
    ax.set_yticks(np.arange(0, h, paso))
    ax.set_xticklabels(np.arange(0, w, paso), fontsize=6, color="yellow")
    ax.set_yticklabels(np.arange(0, h, paso), fontsize=6, color="yellow")
    ax.grid(color="yellow", linewidth=0.4, alpha=0.6)
    ax.tick_params(colors="yellow")
    fig.tight_layout()
    fig.savefig(ruta_salida)
    plt.close(fig)
    print(f"  guardado: {ruta_salida}  (falso color NIR-RE-R, {w}x{h} px, "
          f"cuadricula cada {paso} px)")


# --------------------------------------------------------------------------
# PASO C - ORQUESTADOR
# --------------------------------------------------------------------------

def diagnostico_toma(carpeta_toma, roi_fondo=None, roi_hoja=None,
                     carpeta_salida=None):
    carpeta_toma = Path(carpeta_toma)
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import rutas
    carpeta_salida = Path(carpeta_salida) if carpeta_salida else rutas.diagnostico()
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    prefijo = lote.encontrar_prefijo(carpeta_toma)
    nombre = f"{carpeta_toma.parent.name}_{carpeta_toma.name.replace('visita_', '')}"
    print(f"\n{'=' * 60}\n{nombre}  ({prefijo})\n{'=' * 60}")

    reporte_saturacion(carpeta_toma, prefijo)

    print("\n--- Co-registro + pseudo-reflectancia (modo sin_panel) ---")
    cubo = prep.procesar_toma(carpeta_toma, prefijo, modo="sin_panel")

    print("\n--- Mascara automatica (triple criterio Otsu NDVI+GNDVI+CI_RE) ---")
    indices = seg.calcular_indices(cubo)
    mascara = seg.mascara_hoja(cubo)

    guardar_preview_grid(cubo, carpeta_salida / f"{nombre}_grid.png")

    ruta_mascara = carpeta_salida / f"{nombre}_mascara.png"
    vis_mask = np.where(mascara, 1.0, np.nan)
    nir_fondo = np.nan_to_num(cubo[..., prep.BANDAS.index("NIR")], nan=0.0)
    fig, ax = plt.subplots(figsize=(cubo.shape[1] / 200, cubo.shape[0] / 200), dpi=100)
    ax.imshow(nir_fondo, cmap="gray",
              vmin=0, vmax=np.percentile(nir_fondo, 99))
    ax.imshow(vis_mask, cmap="autumn", alpha=0.6, vmin=0, vmax=1)
    ax.set_title(f"mascara_hoja() -- {nombre}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(ruta_mascara)
    plt.close(fig)
    print(f"  guardado: {ruta_mascara}  (mascara en amarillo sobre banda NIR cruda)")

    print("\n--- Componentes conectados de la mascara (blobs, area >= 2000 px) ---")
    import cv2
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(
        mascara.astype(np.uint8), 8)
    orden = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    for i in orden:
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 2000:
            break
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w0, h0 = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        blob = etiquetas == i
        ci_re_blob = indices["CI_RE"][blob]
        ci_re_blob = ci_re_blob[np.isfinite(ci_re_blob)]
        ndvi_blob = indices["NDVI"][blob]
        ndvi_blob = ndvi_blob[np.isfinite(ndvi_blob)]
        gndvi_blob = indices["GNDVI"][blob]
        gndvi_blob = gndvi_blob[np.isfinite(gndvi_blob)]
        mediana_ci = np.median(ci_re_blob) if ci_re_blob.size else float("nan")
        mediana_ndvi = np.median(ndvi_blob) if ndvi_blob.size else float("nan")
        mediana_gndvi = np.median(gndvi_blob) if gndvi_blob.size else float("nan")
        print(f"  blob en ({x0},{y0},{w0},{h0}), area={area:,} px  "
              f"NDVI={mediana_ndvi:.3f}  GNDVI={mediana_gndvi:.3f}  "
              f"CI_RE={mediana_ci:.3f} (n={ci_re_blob.size})")

    if roi_fondo is not None:
        print()
        seg.diagnostico_reflectancia_roi(
            cubo, roi_fondo, indices, etiqueta="FONDO (sospecha plastico)")
    if roi_hoja is not None:
        print()
        seg.diagnostico_reflectancia_roi(
            cubo, roi_hoja, indices, etiqueta="HOJA sana")

    if roi_fondo is None or roi_hoja is None:
        print(f"\n(ROI_FONDO / ROI_HOJA sin definir todavia -- abre "
              f"'{carpeta_salida / (nombre + '_grid.png')}', lee las "
              "coordenadas y completa las variables al final del script "
              "para la pasada de comparacion.)")

    return cubo, indices, mascara


if __name__ == "__main__":
    # ==========================================================
    # Ajusta esto -- una toma a la vez
    # ==========================================================
    CARPETA_TOMA = Path(
        r"C:\Users\vic_a\Documents\Chlorophyll_Image_Analysis\datos"
        r"\planta_01\visita_2026-07-14"
    )

    # Pasada 1: deja esto en None, corre, y lee las coordenadas del grid.png
    # guardado en salidas_diagnostico/. Pasada 2: completa (x, y, w, h).
    ROI_FONDO = None
    ROI_HOJA = None

    diagnostico_toma(CARPETA_TOMA, roi_fondo=ROI_FONDO, roi_hoja=ROI_HOJA)
