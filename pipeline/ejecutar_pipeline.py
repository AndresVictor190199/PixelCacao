"""
ejecutar_pipeline.py
=====================
Corre el pipeline de indices completo con un solo comando:

    python ejecutar_pipeline.py              # usa el metodo por defecto (ExG)
    python ejecutar_pipeline.py espectral    # o el que se le pase
    python ejecutar_pipeline.py sam2

Este archivo es el unico que ejecutas directamente para CALCULAR INDICES.
Los scripts 01, 02, 05 y 11 son "librerias" -- correrlos no hace nada
visible, solo definen funciones; este es el que las llama en orden.

Los scripts 06, 07 y 08 (estadistica) y 12, 13, 14 (segmentacion) se
corren aparte, tambien aceptando el metodo como argumento. Ver README.md
en la raiz del workspace para el mapa completo.

QUE METODO DE MASCARA USA
-------------------------
Por defecto `rutas.METODO_POR_DEFECTO`, hoy "exg", porque es el que gano
la comparativa del script 12 contra una referencia de color independiente:

    metodo      lona incorporada   pureza    para que sirve
    espectral        11.2 %         75.6 %   el metodo historico; todo lo
                                             publicado hasta 2026-09 lo usa
    exg               0.01 %        98.8 %   ESTE experimento: pixeles de hoja
    sam2              3.8 %         85.5 %   trabajos futuros que necesiten el
                                             OBJETO planta (area de dosel,
                                             crecimiento), no pixeles de hoja

Cada metodo escribe en su propia carpeta (`salidas/<metodo>/`), asi que
correr uno nunca pisa los resultados de otro.
"""

import sys
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import rutas


def _importar(ruta, nombre):
    import importlib.util
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lote = _importar(BASE / "05_lote_indices.py", "lote")


# ============================================================
# CONFIGURACION
# ============================================================

# Si NO capturaste fotos de referencia para el flat field (superficie
# uniforme por banda), deja esto en None -- el pipeline funciona igual.
CARPETA_FLAT_FIELDS = None      # o "flat_fields.npz" si algun dia se genera

# Las rutas de datos y de salida ya no se configuran aqui: viven en
# rutas.py, que es la unica fuente de verdad del framework.


if __name__ == "__main__":
    metodo = sys.argv[1] if len(sys.argv) > 1 else rutas.METODO_POR_DEFECTO
    if metodo not in rutas.METODOS:
        sys.exit(f"metodo desconocido: {metodo!r}. Validos: {rutas.METODOS}")

    print("=" * 64)
    print(f"Procesando el lote completo   (mascara: {metodo})")
    print(f"  datos  : {rutas.DATOS}")
    print(f"  salida : {rutas.metodo(metodo)}")
    print("=" * 64)

    df = lote.procesar_lote(carpeta_flat_fields=CARPETA_FLAT_FIELDS,
                            metodo_mascara=metodo)

    print("\n" + "=" * 64)
    print("Generando las figuras comparativas...")
    print("=" * 64)

    # GNDVI es el indice PRINCIPAL de comparacion (no depende de la banda
    # RE, comprometida por saturacion -- ver "Problema A, segunda vuelta"
    # en CLAUDE.md). CI_RE y NDVI quedan como apoyo/contexto. Los tres se
    # grafican completos (serie + heatmap + boxplot) para poder cruzarlos.
    for indice in ["GNDVI", "CI_RE", "NDVI"]:
        lote.graficar_series_temporales(
            df, indice=f"{indice}_mediana",
            salida=rutas.figura(f"serie_{indice}", metodo))
        lote.graficar_heatmap(
            df, indice=f"{indice}_mediana",
            salida=rutas.figura(f"heatmap_{indice}", metodo))
        lote.graficar_boxplot_distribucion(
            df, indice=indice, metodo_mascara=metodo,
            salida=rutas.figura(f"boxplot_{indice}", metodo))

    print(f"\nListo. Todo quedo en {rutas.metodo(metodo)}:")
    print("  tablas/indices_maestro.csv     una fila por toma (mediana, IQR,")
    print("                                 pct_RE_saturado_en_mascara,")
    print("                                 CI_RE_confiable, metodo_mascara)")
    print("  figuras/serie_GNDVI.png        INDICE PRINCIPAL de comparacion")
    print("  figuras/heatmap_GNDVI.png      planta x visita, anotado")
    print("  figuras/boxplot_GNDVI.png      dispersion dentro de cada toma")
    print("  figuras/*_CI_RE.png, *_NDVI    apoyo/contexto")
    print("  mapas/                         72 mapas de QA (8 plantas x 3 x 3)")
    print("  pixeles/                       72 arrays de pixeles validos")
    print("\nSiguiente paso (estadistica):")
    print(f"  python 07_metricas_completas.py {metodo}")
    print(f"  python 06_estadisticas_avanzadas.py {metodo}")
    print(f"  python 08_figuras_metricas.py {metodo}")
