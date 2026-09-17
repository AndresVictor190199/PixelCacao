"""
14_exg_vs_sam2.py
=================
Comparacion aislada de los dos candidatos de segmentacion sobre RGB (ExG y
SAM2), sin la mascara espectral de por medio. Pedido explicito de Victor:
en fig_mascaras_comparacion.png (script 13) el relleno de la mascara ExG se
dibujaba en azul solido, que se confunde con el azul de la lona de fondo --
justo el color que se supone que la mascara EXCLUYE.

Aqui cada mascara se dibuja como CONTORNO (linea gruesa) + relleno tenue,
no relleno solido: el contorno sigue siendo visible sobre cualquier color de
fondo (lona azul, hoja verde, maceta oscura), y el relleno debil deja ver la
textura real por debajo para poder juzgar a ojo si hay lona adentro.

No se calcula ningun indice de vegetacion aqui tampoco.

Desde la 13a ronda dibuja las mascaras de PRODUCCION (las que entran al
calculo de indices), no las crudas: ExG ya incluye relleno de huecos
foliares y crecimiento por NIR, y con las crudas la figura mostraba una
version del metodo que ya no se usa.
"""

import importlib.util
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import rutas

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]

# magenta y amarillo dorado: ninguno de los dos se confunde con el azul de la
# lona ni con el verde/amarillo-verdoso de la hoja.
C_EXG = "#ff2fa6"
C_SAM = "#ffd400"
C_SOLO_SAM = "#ff4500"   # lo que SAM2 agrega y ExG no -- el relleno de huecos
C_SOLO_EXG = "#00d4ff"   # lo que ExG agrega y SAM2 no


def _importar(ruta, nombre):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fm = _importar(BASE / "13_figuras_mascaras.py", "fm")   # reusa cargar() y pinta()


def pinta_contorno(ax, rgb, mascara, color, alpha_fill=0.22, grosor=2.6, titulo="", sub=2):
    s = (slice(None, None, sub), slice(None, None, sub))
    img, m = rgb[s], mascara[s]
    ax.imshow(img)
    if alpha_fill > 0:
        c = matplotlib.colors.to_rgb(color)
        ov = np.zeros((*m.shape, 4))
        ov[m] = [*c, alpha_fill]
        ax.imshow(ov)
    # RETR_CCOMP trae tambien los contornos de huecos internos (p.ej. el hueco
    # de la maceta dentro del follaje), no solo el borde exterior.
    contornos, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c in contornos:
        c = c.reshape(-1, 2)
        if len(c) > 2:
            xs, ys = np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1])
            ax.plot(xs, ys, color=color, linewidth=grosor)
    ax.set_title(titulo, fontsize=9, loc="left", pad=4)
    ax.set_xticks([]); ax.set_yticks([])


def figura(casos):
    fig, ax = plt.subplots(len(casos), 4, figsize=(17, 4.35 * len(casos)))
    for r, (p, v) in enumerate(casos):
        m, rgb = fm.cargar(p, v)
        exg, sam = m["prod_exg"], m["prod_sam2"]   # PRODUCCION, no crudas

        fm.pinta(ax[r, 0], rgb, titulo=f"{p} · {v}\ncolor real (sin máscara)")
        pinta_contorno(ax[r, 1], rgb, exg, C_EXG,
                       titulo=f"ExG sobre RGB — {100*exg.mean():.1f}% del marco")
        pinta_contorno(ax[r, 2], rgb, sam, C_SAM,
                       titulo=f"SAM2 sobre RGB — {100*sam.mean():.1f}% del marco")

        solo_sam = sam & ~exg
        solo_exg = exg & ~sam
        s = (slice(None, None, 2), slice(None, None, 2))
        ax[r, 3].imshow(rgb[s])
        ov = np.zeros((*solo_sam[s].shape, 4))
        ov[solo_sam[s]] = [*matplotlib.colors.to_rgb(C_SOLO_SAM), .6]
        ov[solo_exg[s]] = [*matplotlib.colors.to_rgb(C_SOLO_EXG), .6]
        ax[r, 3].imshow(ov)
        ax[r, 3].set_xticks([]); ax[r, 3].set_yticks([])
        ax[r, 3].set_title("diferencia\n"
                           f"solo SAM2 (hueco relleno) {100*solo_sam.mean():.1f}% · "
                           f"solo ExG {100*solo_exg.mean():.1f}%",
                           fontsize=9, loc="left", pad=4)

    fig.legend(handles=[Patch(color=C_EXG, label="máscara ExG (contorno magenta)"),
                        Patch(color=C_SAM, label="máscara SAM2 (contorno amarillo)"),
                        Patch(color=C_SOLO_SAM, label="solo SAM2 — hueco relleno (maceta/tierra/sombra)"),
                        Patch(color=C_SOLO_EXG, label="solo ExG")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("ExG vs. SAM2 sobre la foto RGB  ·  sin máscara espectral, sin índices",
                 fontsize=13, y=0.998)
    fig.tight_layout(rect=[0, 0.045, 1, 0.985])
    fig.savefig(rutas.segmentacion("figuras") / "fig_exg_vs_sam2.png", dpi=112, bbox_inches="tight")
    plt.close(fig)
    print("  fig_exg_vs_sam2.png")


if __name__ == "__main__":
    # planta_03/07-14 muestra bien el hueco rectangular de la maceta; planta_01
    # es dosel denso (poca diferencia esperada); planta_08/07-20 es el peor
    # caso de contaminacion espectral en el script 12, se mantiene aqui para
    # poder comparar la misma toma entre figuras.
    casos = [("planta_01", "2026-07-06"), ("planta_03", "2026-07-14"),
             ("planta_05", "2026-07-20"), ("planta_08", "2026-07-20")]
    figura(casos)

    filas = []
    for p in PLANTAS:
        for v in VISITAS:
            try:
                m, _ = fm.cargar(p, v)
            except Exception:
                continue
            exg, sam = m["prod_exg"], m["prod_sam2"]
            inter, union = (exg & sam).sum(), (exg | sam).sum()
            filas.append({"planta": p, "visita": v,
                          "pct_exg": 100 * exg.mean(), "pct_sam2": 100 * sam.mean(),
                          "pct_solo_sam2": 100 * (sam & ~exg).mean(),
                          "pct_solo_exg": 100 * (exg & ~sam).mean(),
                          "iou": inter / max(union, 1)})
    df = pd.DataFrame(filas)
    print(f"\npromedio sobre {len(df)} tomas:")
    print(df[["pct_exg", "pct_sam2", "pct_solo_sam2", "pct_solo_exg", "iou"]]
          .mean().round(3).to_string())
