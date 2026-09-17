"""
13_figuras_mascaras.py
======================
Figuras de la comparacion de modelos de segmentacion. Solo mascaras: aqui
no se calcula ni se dibuja ningun indice de vegetacion.

Lee lo que dejo 12_evaluacion_mascaras.py (npz por toma + CSV) y vuelve a
leer el JPG solo para tener color real de fondo, que es sobre lo unico que
un humano puede juzgar directamente si un pixel es hoja o es lona.

    fig_comparacion_<planta>.png     UNA POR PLANTA: sus 3 misiones x
                                     [color real, espectral, ExG, SAM2,
                                     discrepancia], con metricas por panel
    fig_mascaras_metricas_<etapa>.png  los metodos en las cuatro medidas,
                                     en version "produccion" y "cruda"

Se dibujan las mascaras de PRODUCCION -- las que entran al calculo de
indices. Hasta la 12a ronda se dibujaban las CRUDAS y las figuras seguian
mostrando un ExG anterior al relleno de huecos y al crecimiento por NIR.

Eliminadas en la 13a ronda: `fig_mascaras_zoom.png` (ya cumplio su papel de
probar la contaminacion de la mascara espectral) y `fig_mascaras_contacto.png`
(las 24 tomas en pequeno, superada por las figuras por planta, donde cada
panel es lo bastante grande para juzgar un borde de hoja).

Paleta: no se usan los acentos del informe (moss/slate/rust), que segun el
validador no sirven como categorias -- moss vs slate da dE=10.1 y moss vs
rust colapsa a 3.8 bajo protanopia. Aqui las tres categorias son magenta,
amarillo y rojo-naranja: NINGUNA azul, porque la lona de fondo es azul y el
relleno se confundiria con ella; ninguna verde, que es el color de la hoja.
"""

import glob
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.patches import Patch
from PIL import Image

import importlib.util

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import rutas

DATOS = rutas.DATOS

# Ninguno puede ser AZUL: la lona de fondo es azul y el relleno se confundiria
# con ella -- justo el color que la mascara debe excluir. Tampoco verde, que es
# el de la hoja. Magenta / amarillo / rojo-naranja se distinguen de los dos
# fondos y entre si.
C_ESP, C_EXG, C_SAM = "#e0409f", "#ffd400", "#ff2e00"
PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
METODOS = ["espectral", "exg", "sam2", "sam2_exg"]
# las de PRODUCCION son las que de verdad entran al calculo de indices
METODOS_PROD = ["espectral", "exg", "sam2"]
ETIQ = {"espectral": "espectral (actual)", "exg": "ExG sobre RGB",
        "sam2": "SAM2 sobre RGB", "sam2_exg": "SAM2 ∩ ExG"}


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _importar(BASE / "11_mascara_rgb.py", "mr")


def cargar(planta, visita):
    """Mascaras + color real, todo en el marco MS."""
    z = np.load(rutas.mascara_npz(planta, visita))
    forma = tuple(z["forma"])
    n = forma[0] * forma[1]
    m = {k: np.unpackbits(z[k])[:n].astype(bool).reshape(forma)
         for k in z.files if k != "forma"}

    carpeta = DATOS / planta / f"visita_{visita}"
    rgb = np.array(Image.open(sorted(glob.glob(str(carpeta / "*_D.JPG")))[0]).convert("RGB"))
    pref = Path(sorted(glob.glob(str(carpeta / "*_MS_NIR.TIF")))[0]).name.replace("_NIR.TIF", "")
    H, _ = mr.registrar_rgb_a_ms(rgb, tifffile.imread(str(carpeta / f"{pref}_G.TIF")))
    rgb_ms = cv2.warpPerspective(rgb, H, (forma[1], forma[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return m, rgb_ms


def pinta(ax, rgb, mascara=None, color=None, alpha=0.45, titulo="", sub=2):
    s = (slice(None, None, sub), slice(None, None, sub))
    ax.imshow(rgb[s])
    if mascara is not None:
        c = matplotlib.colors.to_rgb(color)
        ov = np.zeros((*mascara[s].shape, 4))
        ov[mascara[s]] = [*c, alpha]
        ax.imshow(ov)
    ax.set_title(titulo, fontsize=9, loc="left", pad=4)
    ax.set_xticks([]); ax.set_yticks([])


# --------------------------------------------------------------------------
# FIGURA 1 - comparacion sobre color real
# --------------------------------------------------------------------------

def figura_comparacion(planta):
    """
    Una figura POR PLANTA: sus 3 misiones x los 3 metodos, sobre color real.

    Cambio de la 13a ronda, a pedido de Victor. Antes era una sola figura con
    4 tomas sueltas; ahora se genera una por planta con sus 3 visitas. Con 24
    tomas en una sola lamina cada panel queda demasiado chico para juzgar un
    borde de hoja, que es justo lo que hay que poder ver aqui.

    Se dibujan las mascaras de PRODUCCION (las que entran al calculo de
    indices), no las crudas. Hasta la 12a ronda estas figuras mostraban las
    crudas, y por eso seguian reflejando una version del metodo ExG anterior
    al relleno de huecos y al crecimiento por NIR.
    """
    fig, ax = plt.subplots(len(VISITAS), 5, figsize=(19.5, 4.1 * len(VISITAS)))
    ax = np.atleast_2d(ax)

    for r, v in enumerate(VISITAS):
        m, rgb = cargar(planta, v)
        fondo, hoja = m["ref_fondo"], m["ref_hoja"]
        nh = max(int(hoja.sum()), 1)

        pinta(ax[r, 0], rgb, titulo=f"{planta} · M{r+1} ({v})\ncolor real, sin máscara")
        for c, (clave, etiq, color) in enumerate(
                [("espectral", "espectral", C_ESP), ("exg", "ExG sobre RGB", C_EXG),
                 ("sam2", "SAM2 sobre RGB", C_SAM)], start=1):
            k = m[f"prod_{clave}"]
            n = max(k.sum(), 1)
            pinta(ax[r, c], rgb, k, color,
                  titulo=f"{etiq}\n{100*k.mean():.1f}% del marco · "
                         f"lona {100*(k & fondo).sum()/n:.2f}%\n"
                         f"recobra {100*(k & hoja).sum()/nh:.0f}% · "
                         f"pureza {100*(k & hoja).sum()/n:.0f}%")

        solo_e = m["prod_espectral"] & ~m["prod_exg"]
        solo_x = m["prod_exg"] & ~m["prod_espectral"]
        s = (slice(None, None, 2), slice(None, None, 2))
        ax[r, 4].imshow(rgb[s])
        ov = np.zeros((*solo_e[s].shape, 4))
        ov[solo_e[s]] = [*matplotlib.colors.to_rgb(C_ESP), 0.55]
        ov[solo_x[s]] = [*matplotlib.colors.to_rgb(C_EXG), 0.55]
        ax[r, 4].imshow(ov)
        ax[r, 4].set_xticks([]); ax[r, 4].set_yticks([])
        ax[r, 4].set_title("discrepancia espectral vs ExG\n"
                           f"solo espectral {100*solo_e.mean():.1f}% · "
                           f"solo ExG {100*solo_x.mean():.1f}%",
                           fontsize=9, loc="left", pad=4)

    fig.legend(handles=[Patch(color=C_ESP, label="espectral (método histórico)"),
                        Patch(color=C_EXG, label="ExG sobre RGB (método actual)"),
                        Patch(color=C_SAM, label="SAM2 sobre RGB")],
               loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.008))
    fig.suptitle(f"{planta} — máscaras de PRODUCCIÓN sobre color real, las 3 misiones\n"
                 "lona = fondo incorporado · recobra = % del verde inequívoco captado · "
                 "pureza = % de la máscara que es verde inequívoco",
                 fontsize=12.5, y=0.999, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0.018, 1, 0.965], h_pad=3.2)
    salida = rutas.segmentacion("figuras") / f"fig_comparacion_{planta}.png"
    fig.savefig(salida, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


# --------------------------------------------------------------------------
# FIGURA 2 - resumen de metricas
# --------------------------------------------------------------------------

def figura_metricas(df, etapa="produccion"):
    """
    Resumen de las cuatro medidas por metodo.

    `etapa="produccion"` (por defecto) mide las mascaras que realmente entran
    al calculo de indices; `etapa="cruda"` mide solo el segmentador, con los
    filtros de sombra y especular desactivados. Hasta la 12a ronda esta
    figura solo existia en version cruda y por eso mostraba un ExG anterior
    al relleno de huecos y al crecimiento por NIR.
    """
    sub = df[df.etapa == etapa]
    metodos = [m for m in METODOS if m in set(sub.metodo)]
    res = sub.groupby("metodo")[["contaminacion", "pct_hoja_segura", "recobrado"]].mean()
    g = sub.groupby(["metodo", "planta"])["px"]
    res["cv_area"] = ((g.std() / g.mean()).groupby("metodo").mean() * 100)
    res = res.loc[metodos]
    cols = dict(zip(METODOS, [C_ESP, C_EXG, C_SAM, "#7a5ea8"]))
    cols = [cols[m] for m in metodos]

    paneles = [
        ("contaminacion", "Contaminación por lona\n(% de la máscara que es fondo azul)", "menor es mejor"),
        ("pct_hoja_segura", "Pureza\n(% de la máscara que es verde inequívoco)", "mayor es mejor"),
        ("recobrado", "Recobrado\n(% del verde inequívoco capturado)", "mayor es mejor"),
        ("cv_area", "Inestabilidad entre visitas\n(CV del área de la misma planta)", "menor es mejor"),
    ]
    n = len(metodos)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
    for a, (col, tit, nota) in zip(ax, paneles):
        v = res[col].values
        a.bar(range(n), v, color=cols, width=.68)
        for i, y in enumerate(v):
            a.text(i, y, f"{y:.3f}" if y < 0.1 else (f"{y:.2f}" if y < 1 else f"{y:.1f}"),
                   ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        a.set_xticks(range(n))
        a.set_xticklabels([ETIQ[m].replace(" ", "\n", 1) for m in metodos], fontsize=8.5)
        a.set_title(tit, fontsize=10)
        a.text(.98, .96, nota, transform=a.transAxes, ha="right", va="top",
               fontsize=8, style="italic", color="#555")
        a.set_ylim(0, max(v) * 1.25)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=.25)
    fig.suptitle(f"Modelos de segmentación contra una referencia de color independiente  ·  "
                 f"24 tomas  ·  máscaras de {etapa.upper()}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    salida = rutas.segmentacion("figuras") / f"fig_mascaras_metricas_{etapa}.png"
    fig.savefig(salida, dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"  {salida.name}")


if __name__ == "__main__":
    df = pd.read_csv(rutas.segmentacion("tablas") / "evaluacion_mascaras.csv")
    print("Figuras de comparacion de mascaras\n")
    for planta in PLANTAS:
        figura_comparacion(planta)
    print()
    figura_metricas(df, "produccion")
    figura_metricas(df, "cruda")

    prod = df[df.etapa == "produccion"]
    print("\n--- resumen de PRODUCCION (lo que entra al calculo de indices) ---")
    print(prod.groupby("metodo")[["pct_encuadre", "contaminacion",
                                  "pct_hoja_segura", "recobrado"]].mean().round(2).to_string())
