"""
paleta.py
=========
Mapas de color compartidos por las figuras de valores (mapas de calor).

Por que existe: hasta la 16a ronda `graficar_heatmap()` usaba `RdYlGn`, un
mapa DIVERGENTE rojo-amarillo-verde, para representar una MAGNITUD. Tres
problemas a la vez:
  1. divergente para magnitud sugiere un punto neutro que no existe;
  2. rojo contra verde no se distingue con daltonismo rojo-verde;
  3. el texto se elegia por posicion en la escala, no por el color real de
     la celda, asi que caia texto blanco sobre el amarillo claro del centro.

Reglas que se aplican aqui:
  - magnitud (valor de un indice)     -> SECUENCIAL, un solo tono, claro->oscuro
  - cambio con signo (delta entre misiones) -> DIVERGENTE, dos tonos opuestos
    (azul/rojo) con gris neutro en el cero y brazos del mismo largo
  - el color del texto se decide por la LUMINANCIA de la celda ya pintada

Los tonos azules son la rampa secuencial de referencia validada (pasos
100-700). El brazo rojo se construyo con luminosidad pareada a la del azul
en cada ancla, para que ninguno de los dos signos pese mas a la vista.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
BLANCO = "#ffffff"

AZUL_100_700 = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
                "#0d366b"]

SECUENCIAL = LinearSegmentedColormap.from_list("azul_secuencial", AZUL_100_700)

# azul = aumento, rojo = disminucion, gris = sin cambio. Anclas pareadas en
# luminosidad: #184f95 ~ #a8302f (oscuras), #86b6ef ~ #efa39b (medias).
DIVERGENTE = LinearSegmentedColormap.from_list(
    "azul_rojo", ["#a8302f", "#efa39b", "#f0efec", "#86b6ef", "#184f95"])


def luminancia(rgb):
    """Luminancia relativa WCAG de un color RGB en [0, 1]."""
    c = np.asarray(rgb[:3], dtype=float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def color_texto(rgba):
    """Tinta oscura o blanca, la que de MAS contraste sobre la celda pintada."""
    L = luminancia(rgba)
    contraste_negro = (L + 0.05) / (luminancia(to_rgb(TINTA)) + 0.05)
    contraste_blanco = 1.05 / (L + 0.05)
    return TINTA if contraste_negro >= contraste_blanco else BLANCO
