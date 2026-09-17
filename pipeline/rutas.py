"""
rutas.py
========
UNICA fuente de verdad de donde vive cada archivo del framework.

Por que existe: hasta la septima ronda cada script construia sus rutas a
mano (`SALIDAS / f"{planta}_{visita}_{sufijo}{indice}_px.npy"`), con el
metodo de mascara metido como SUFIJO en el nombre del archivo. Con tres
metodos (espectral / exg / sam2) eso dejaba 432 archivos sueltos en una
sola carpeta y obligaba a repetir la logica del sufijo en seis scripts
distintos. Cualquier cambio de estructura habia que hacerlo seis veces.

Ahora el metodo es una CARPETA, no un sufijo, y las tres quedan con la
MISMA estructura interna -- comparar dos metodos es comparar dos
carpetas iguales:

    pipeline/salidas/
        cubos/                  planta_XX_visita_cubo.npy  (24, ~3.5 GB)
                                compartidos: el cubo de reflectancia NO
                                depende del metodo de mascara
        espectral/              \
            pixeles/            |  un juego completo de resultados
            mapas/              |  por cada metodo de mascara,
            tablas/             |  con estructura identica
            figuras/            |
        exg/                    |
        sam2/                   /
        segmentacion/           comparacion ENTRE metodos (no pertenece
            mascaras/           a ninguno): mascaras npz, evaluacion,
            tablas/             figuras de comparacion
            figuras/
        diagnostico/            salidas de test_diagnostico_completo.py

Uso tipico desde cualquier script:

    rutas = _importar(BASE / "rutas.py", "rutas")     # o: import rutas
    cubo = np.load(rutas.cubo("planta_01", "2026-07-06"))
    np.save(rutas.px("planta_01", "2026-07-06", "GNDVI", "exg"), datos)
    fig.savefig(rutas.figuras("exg") / "est_potencia.png")

Todas las funciones que devuelven una CARPETA la crean si no existe, asi
que no hace falta un mkdir suelto en cada script.
"""

from pathlib import Path

BASE = Path(__file__).parent          # pipeline/
RAIZ = BASE.parent                    # Chlorophyll_Image_Analysis/

# --- entrada ---
DATOS = RAIZ / "datos"                # datos/planta_XX/visita_YYYY-MM-DD/
DATOS_CRUDOS = RAIZ / "datos_crudos"  # copias originales de la tarjeta SD
MODELOS = RAIZ / "modelos"            # checkpoints de SAM2
ENTREGABLES = RAIZ / "entregables"    # informes html/pdf

# --- salida ---
SALIDAS = BASE / "salidas"
CUBOS = SALIDAS / "cubos"

METODOS = ("espectral", "exg", "sam2")

# Metodo de mascara por defecto de ESTE experimento. ExG gano la
# comparativa del script 12: ~0 % de lona incorporada contra 11.2 % de la
# espectral y 3.8 % de SAM2 (ver CLAUDE.md, quinta y septima ronda).
METODO_POR_DEFECTO = "exg"


def _crear(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------
# CARPETAS
# --------------------------------------------------------------------------

def cubos():
    """Cubos de pseudo-reflectancia, compartidos por los tres metodos."""
    return _crear(CUBOS)


def metodo(m=METODO_POR_DEFECTO):
    """Raiz de los resultados de un metodo de mascara."""
    if m not in METODOS:
        raise ValueError(f"metodo desconocido: {m!r}. Validos: {METODOS}")
    return _crear(SALIDAS / m)


def pixeles(m=METODO_POR_DEFECTO):
    """<metodo>/pixeles/ -- los _px.npy de cada toma e indice."""
    return _crear(metodo(m) / "pixeles")


def mapas(m=METODO_POR_DEFECTO):
    """<metodo>/mapas/ -- un PNG de QA por toma e indice."""
    return _crear(metodo(m) / "mapas")


def tablas(m=METODO_POR_DEFECTO):
    """<metodo>/tablas/ -- CSV de indices y de estadistica."""
    return _crear(metodo(m) / "tablas")


def figuras(m=METODO_POR_DEFECTO):
    """<metodo>/figuras/ -- series, heatmaps, boxplots, est_*, met_*."""
    return _crear(metodo(m) / "figuras")


def segmentacion(sub=None, metodo=None):
    """
    salidas/segmentacion/ -- lo que COMPARA metodos entre si.

    `sub` acepta "mascaras", "tablas" o "figuras".

    `metodo` (13a ronda) subdivide las FIGURAS por segmentador, porque hay
    dos familias de laminas que se ven parecidas pero no lo son:
        figuras/exg/    lo que produce el metodo de este experimento
        figuras/sam2/   lo mismo calculado con SAM2
        figuras/        (sin metodo) las que COMPARAN los metodos entre si
                        y por tanto no pertenecen a ninguno
    Sin esa separacion era facil mirar una figura de SAM2 creyendo que era
    de ExG -- ya paso una vez con las figuras que quedaron desactualizadas.
    """
    p = SALIDAS / "segmentacion"
    if sub:
        p = p / sub
        if metodo:
            p = p / metodo
    return _crear(p)


def diagnostico():
    return _crear(SALIDAS / "diagnostico")


# --------------------------------------------------------------------------
# ARCHIVOS
# --------------------------------------------------------------------------

def cubo(planta, visita):
    """El cubo de una toma. Es el mismo para los tres metodos de mascara."""
    return cubos() / f"{planta}_{visita}_cubo.npy"


def px(planta, visita, indice, m=METODO_POR_DEFECTO):
    """Todos los pixeles validos de un indice en una toma (array 1D)."""
    return pixeles(m) / f"{planta}_{visita}_{indice}_px.npy"


def mapa(planta, visita, indice, m=METODO_POR_DEFECTO):
    """Mapa PNG de QA de un indice en una toma."""
    return mapas(m) / f"{planta}_{visita}_{indice}.png"


def mascara_npz(planta, visita):
    """Las 4 mascaras de una toma empaquetadas (script 12)."""
    return segmentacion("mascaras") / f"{planta}_{visita}_mascaras.npz"


def tabla(nombre, m=METODO_POR_DEFECTO):
    """Un CSV de resultados del metodo `m`. `nombre` va sin extension."""
    return tablas(m) / f"{nombre}.csv"


def figura(nombre, m=METODO_POR_DEFECTO):
    """Un PNG de resultados del metodo `m`. `nombre` va sin extension."""
    return figuras(m) / f"{nombre}.png"
