"""
08_figuras_metricas.py
=======================
Figuras del reporte de metricas estadisticas. Consume lo que dejo
`07_metricas_completas.py` (CSV + submuestra pareada de pixeles); no vuelve
a leer los cubos.

Salidas (en salidas/):
    met_medias_heatmap.png        media de los 8 indices en las 24 tomas
    met_medias_por_indice.png     media +/- SD por toma, un panel por indice
    met_distribucion_cajas.png    caja + bigotes + media + min/max + outliers
    met_correlacion.png           matriz R^2 entre indices (pixel y toma)
    met_incidencia_severidad.png  incidencia vs severidad
    met_moran.png                 autocorrelacion espacial

Paleta: azul/naranja categoricos validados (los acentos del informe fallan
los checks de separacion como paleta de datos, ver CLAUDE.md). Las matrices
de correlacion usan una rampa secuencial de un solo tono, y los mapas de
media una divergente con gris en el centro (es una desviacion respecto a la
media del indice: tiene polaridad).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import rutas

PLANTAS = [f"planta_{i:02d}" for i in range(1, 9)]
VISITAS = ["2026-07-06", "2026-07-14", "2026-07-20"]
ORDEN_IND = ["GNDVI", "NDVI", "NDRE", "CI_RE", "CI_green", "CVI", "RE_R", "MSR_RE"]
ETIQ_IND = {"GNDVI": "GNDVI", "NDVI": "NDVI", "NDRE": "NDRE", "CI_RE": "CI$_{RE}$",
            "CI_green": "CI$_{green}$", "CVI": "CVI", "RE_R": "RE/R",
            "MSR_RE": "MSR$_{RE}$"}
VARIEDAD = {"planta_01": "Nacional", "planta_02": "Nacional", "planta_03": "Nacional",
            "planta_04": "Nacional", "planta_05": "Nacional",
            "planta_06": "CCN51", "planta_07": "CCN51", "planta_08": "CCN51"}

C_NAC, C_CCN = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "axes.grid": True, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 11, "figure.dpi": 160,
})

TOMAS = [(p, v) for p in PLANTAS for v in VISITAS]
ETIQ_TOMA = [f"{p.replace('planta_','pl')}·M{VISITAS.index(v)+1}" for p, v in TOMAS]


def _color(p):
    return C_NAC if VARIEDAD[p] == "Nacional" else C_CCN


# --------------------------------------------------------------------------

def fig_medias_heatmap(df, salida):
    """
    Media de cada indice en cada imagen segmentada (24 x 8).

    Cada indice vive en una escala distinta (GNDVI ~0.5, CVI ~1.0, RE_R ~5),
    asi que la celda muestra la desviacion estandarizada respecto a la media
    de ESE indice: cuantas SD por encima/debajo del promedio de las 24 tomas.
    Eso hace comparables las columnas. El numero crudo va en el CSV.
    """
    piv = df.pivot_table(index=["planta", "visita"], columns="indice", values="media")
    piv = piv.reindex([(p, v) for p, v in TOMAS])[ORDEN_IND]
    z = (piv - piv.mean()) / piv.std()

    fig, ax = plt.subplots(figsize=(8.2, 8.6))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(ORDEN_IND)))
    ax.set_xticklabels([ETIQ_IND[i] for i in ORDEN_IND], rotation=35, ha="right")
    ax.set_yticks(range(len(TOMAS)))
    ax.set_yticklabels(ETIQ_TOMA, fontsize=7)
    for et, (p, _) in zip(ax.get_yticklabels(), TOMAS):
        et.set_color(_color(p))
    for i in range(len(TOMAS)):
        for j, ind in enumerate(ORDEN_IND):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}",
                    ha="center", va="center", fontsize=6,
                    color="white" if abs(z.values[i, j]) > 1.6 else INK2)
    ax.set_xticks(np.arange(-.5, len(ORDEN_IND)), minor=True)
    ax.set_yticks(np.arange(-.5, len(TOMAS)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.45, pad=0.02)
    cb.set_label("desviaciones estándar respecto a la media del índice", fontsize=8)
    ax.set_title("Media de cada índice en cada imagen segmentada\n"
                 "(número = valor real; color = posición relativa dentro del índice)",
                 loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(salida)
    plt.close(fig)


def fig_medias_por_indice(df, salida):
    """Media +/- 1 SD de los pixeles de cada toma, un panel por indice."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for ax, ind in zip(axes.ravel(), ORDEN_IND):
        sub = df[df.indice == ind]
        for k, (p, v) in enumerate(TOMAS):
            r = sub[(sub.planta == p) & (sub.visita == v)].iloc[0]
            ax.errorbar(k, r["media"], yerr=r["sd"], fmt="o", ms=3.2,
                        color=_color(p), ecolor=_color(p), elinewidth=0.9,
                        alpha=0.85, capsize=0)
        ax.set_title(ETIQ_IND[ind], loc="left")
        ax.set_xticks([1 + 3 * i for i in range(8)])
        ax.set_xticklabels([p.replace("planta_", "") for p in PLANTAS], fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelsize=7.5)
    axes[0, 0].set_ylabel("media ± 1 SD de píxeles")
    axes[1, 0].set_ylabel("media ± 1 SD de píxeles")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_NAC, ms=5, label="Nacional"),
                        Line2D([], [], marker="o", ls="", color=C_CCN, ms=5, label="CCN51")],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Media por toma — 3 puntos por planta (una por misión). "
                 "La barra es la dispersión DENTRO de la imagen, no el error de la media.",
                 fontsize=10, y=0.99)
    fig.tight_layout(rect=[0, 0.045, 1, 0.955])
    fig.savefig(salida)
    plt.close(fig)


def fig_cajas(df, salida, indices=("GNDVI", "NDVI", "CI_RE")):
    """
    Caja + bigotes construida desde los estadisticos ya calculados.

    Se dibuja a mano (no con boxplot()) porque marcar los fliers reales
    supondria pintar cientos de miles de puntos por caja. En su lugar:
    caja = Q1..Q3, linea = mediana, rombo = media, bigotes = vallas de Tukey,
    barras finas = min y max reales, y el % de outliers va como texto.
    """
    fig, axes = plt.subplots(len(indices), 1, figsize=(11.5, 3.05 * len(indices)))
    for ax, ind in zip(np.atleast_1d(axes), indices):
        sub = df[df.indice == ind].set_index(["planta", "visita"])
        for k, (p, v) in enumerate(TOMAS):
            r = sub.loc[(p, v)]
            c = _color(p)
            ax.add_patch(plt.Rectangle((k - 0.30, r.p25), 0.60, r.p75 - r.p25,
                                       facecolor=c, alpha=0.35, edgecolor=c, lw=1))
            ax.plot([k - 0.30, k + 0.30], [r["mediana"]] * 2, color=c, lw=1.8)
            ax.plot([k, k], [max(r.cerca_out_bajo, r["min"]), r.p25], color=c, lw=0.9)
            ax.plot([k, k], [r.p75, min(r.cerca_out_alto, r["max"])], color=c, lw=0.9)
            ax.plot([k], [r["media"]], marker="D", ms=3.6, color=INK, zorder=4)
            ax.plot([k - 0.14, k + 0.14], [r["min"]] * 2, color=MUTED, lw=0.8)
            ax.plot([k - 0.14, k + 0.14], [r["max"]] * 2, color=MUTED, lw=0.8)
        ax.set_ylabel(ETIQ_IND[ind])
        ax.set_xticks(range(len(TOMAS)))
        ax.set_xticklabels(ETIQ_TOMA, rotation=90, fontsize=6.5)
        ax.grid(axis="x", visible=False)
        pct = df[df.indice == ind].pct_outliers.mean()
        ax.set_title(f"{ETIQ_IND[ind]} — outliers de Tukey: {pct:.1f}% de los píxeles en promedio",
                     loc="left", fontsize=9.5)
    fig.legend(handles=[
        Line2D([], [], marker="D", ls="", color=INK, ms=5, label="media"),
        Line2D([], [], color=INK2, lw=1.8, label="mediana"),
        Line2D([], [], color=MUTED, lw=0.9, label="bigote = valla de Tukey · barra fina = mín/máx real"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(salida)
    plt.close(fig)


def fig_correlacion(salida, metodo=None):
    """Matriz R^2 entre indices, a nivel de pixel y a nivel de toma."""
    metodo = metodo or rutas.METODO_POR_DEFECTO
    r2px = pd.read_csv(rutas.tabla("correlacion_pixel", metodo), index_col=0).loc[ORDEN_IND, ORDEN_IND]
    r2tm = pd.read_csv(rutas.tabla("correlacion_toma", metodo), index_col=0).loc[ORDEN_IND, ORDEN_IND]

    # el n de pixeles se lee del npz de muestras, no se escribe a mano: cambia
    # con el metodo de mascara (867 mil con la espectral, 664 mil con ExG)
    z = np.load(rutas.tablas(metodo) / "_muestra_pixeles.npz")
    n_px = sum(z[k].shape[0] for k in z.files if k != "orden")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    for ax, M, tit in zip(axes, [r2px, r2tm],
                          [f"Nivel píxel ({n_px:,} píxeles pareados)".replace(",", " "),
                           "Nivel toma (24 medias)"]):
        im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(ORDEN_IND)))
        ax.set_xticklabels([ETIQ_IND[i] for i in ORDEN_IND], rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(ORDEN_IND)))
        ax.set_yticklabels([ETIQ_IND[i] for i in ORDEN_IND], fontsize=8)
        for i in range(len(ORDEN_IND)):
            for j in range(len(ORDEN_IND)):
                v = M.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 else INK2)
        ax.set_title(tit, loc="left", fontsize=10)
        ax.set_xticks(np.arange(-.5, len(ORDEN_IND)), minor=True)
        ax.set_yticks(np.arange(-.5, len(ORDEN_IND)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.4)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, label="R²")
    fig.suptitle("Correlación cruzada entre índices — R² (proporción de varianza compartida)",
                 fontsize=11, y=0.98, x=0.02, ha="left")
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)


def fig_familias_indices(salida, metodo=None):
    """
    Agrupa los 8 indices por lo que MIDEN, no por como se llaman.

    Se agrupa con enlace promedio sobre la distancia 1 - R^2 a nivel de
    pixel. La pregunta que contesta: si dos indices comparten el 95 % de su
    varianza, calcular los dos no aporta nada que no aporte uno solo. Al
    reves, dos indices con R^2 cerca de 0 son ejes de informacion
    INDEPENDIENTES -- perder uno no se compensa con el otro.

    Panel izquierdo: dendrograma (que se junta con que, y a que altura).
    Panel derecho: la misma matriz reordenada por familia, con las cajas
    dibujadas. La estructura de bloques que aparece en la diagonal ES el
    resultado: 8 columnas, ~4 bloques.
    """
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
    from scipy.spatial.distance import squareform

    metodo = metodo or rutas.METODO_POR_DEFECTO
    R2 = pd.read_csv(rutas.tabla("correlacion_pixel", metodo),
                     index_col=0).loc[ORDEN_IND, ORDEN_IND]
    D = 1 - R2.values
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2                      # simetriza el ruido numerico
    Z = linkage(squareform(D, checks=False), "average")
    grupos = fcluster(Z, 4, "maxclust")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4),
                                   gridspec_kw={"width_ratios": [1, 1.25]})

    dn = dendrogram(Z, labels=[ETIQ_IND[i] for i in ORDEN_IND], ax=ax1,
                    color_threshold=0.55, above_threshold_color="#a8a69e",
                    orientation="left")
    ax1.set_xlabel("distancia  =  1 − R²   (0 = miden lo mismo)")
    ax1.axvline(0.55, color=C_CCN, ls="--", lw=1.2)
    ax1.text(0.55, ax1.get_ylim()[1] * 0.99, " corte usado\n para las familias",
             color=C_CCN, fontsize=7.5, va="top")
    ax1.set_title("Qué índices miden lo mismo", loc="left", fontsize=10.5)
    ax1.grid(axis="y", visible=False)
    ax1.spines[["top", "right", "left"]].set_visible(False)

    # matriz reordenada segun el dendrograma, con cajas por familia
    orden = [ORDEN_IND[i] for i in dn["leaves"]][::-1]
    M = R2.loc[orden, orden]
    im = ax2.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            v = M.values[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if v > 0.55 else INK2)
    g_ord = [grupos[ORDEN_IND.index(n)] for n in orden]
    ini = 0
    for k in range(1, len(g_ord) + 1):
        if k == len(g_ord) or g_ord[k] != g_ord[ini]:
            ax2.add_patch(plt.Rectangle((ini - .5, ini - .5), k - ini, k - ini,
                                        fill=False, edgecolor=C_CCN, linewidth=2.4))
            ini = k
    ax2.set_xticks(range(8)); ax2.set_yticks(range(8))
    ax2.set_xticklabels([ETIQ_IND[n] for n in orden], rotation=40, ha="right", fontsize=8)
    ax2.set_yticklabels([ETIQ_IND[n] for n in orden], fontsize=8)
    ax2.set_title("La misma matriz, reordenada por familia", loc="left", fontsize=10.5)
    ax2.grid(visible=False)
    fig.colorbar(im, ax=ax2, shrink=0.72, pad=0.02, label="R²")

    fig.suptitle("Los 8 índices son en realidad ~4 mediciones distintas",
                 fontsize=12, y=1.0, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(salida, bbox_inches="tight")
    plt.close(fig)


def fig_incidencia_severidad(salida, metodo=None):
    """
    Incidencia vs severidad. El punto de separarlas: la mediana las mezcla.

    Dos plantas con la misma mediana pueden tener poca superficie muy
    afectada (severidad alta, incidencia baja) o mucha superficie levemente
    afectada (lo contrario). Aqui se ven como posiciones distintas del plano.
    """
    d = pd.read_csv(rutas.tabla("incidencia_severidad", metodo or rutas.METODO_POR_DEFECTO))
    d = d[d.indice == "GNDVI"]
    prom = d.groupby(["planta", "variedad", "dosis_ug_L"])[
        ["incidencia_pct", "severidad_pct"]].mean().reset_index()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    for var, c in [("Nacional", C_NAC), ("CCN51", C_CCN)]:
        s = prom[prom.variedad == var]
        ax.scatter(s.incidencia_pct, s.severidad_pct, s=40 + 55 * s.dosis_ug_L,
                   color=c, alpha=0.8, edgecolor=SURFACE, linewidth=1.4, label=var)
        for r in s.itertuples():
            ax.annotate(f"{r.planta.replace('planta_','')} · {r.dosis_ug_L:g}",
                        (r.incidencia_pct, r.severidad_pct),
                        textcoords="offset points", xytext=(9, -3), fontsize=7.5, color=MUTED)
    ax.set_xlabel("incidencia (% de píxeles bajo el umbral de control)")
    ax.set_ylabel("severidad (% por debajo del umbral)")
    ax.set_title("Incidencia y severidad son ejes distintos\n(tamaño del punto = dosis)",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    for var, c in [("Nacional", C_NAC), ("CCN51", C_CCN)]:
        s = d[d.variedad == var]
        for p, sp in s.groupby("planta"):
            sp = sp.sort_values("visita")
            ax2.plot(range(3), sp.incidencia_pct, marker="o", ms=4, lw=1.3,
                     color=c, alpha=0.75)
            ax2.annotate(p.replace("planta_", ""), (2, sp.incidencia_pct.iloc[-1]),
                         textcoords="offset points", xytext=(5, -2), fontsize=7, color=MUTED)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([f"Misión {i+1}" for i in range(3)])
    ax2.set_ylabel("incidencia (%)")
    ax2.set_title("Incidencia por misión", loc="left", fontsize=10)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(salida)
    plt.close(fig)


def fig_moran(df, salida):
    """I de Moran: cuanto se agrupan espacialmente los valores del indice."""
    sub = df[df.indice.isin(["GNDVI", "NDVI", "CI_RE"])].dropna(subset=["moran_i"])
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    for j, ind in enumerate(["GNDVI", "NDVI", "CI_RE"]):
        s = sub[sub.indice == ind]
        x = np.full(len(s), j) + np.linspace(-0.2, 0.2, len(s))
        ax.scatter(x, s.moran_i, s=34,
                   c=[_color(p) for p in s.planta],
                   edgecolor=SURFACE, linewidth=1.1, zorder=3)
        ax.plot([j - 0.32, j + 0.32], [s.moran_i.mean()] * 2, color=INK, lw=2, zorder=4)
    ax.axhline(0, color="#c3c2b7", lw=1.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["GNDVI", "NDVI", "CI$_{RE}$"])
    ax.set_ylabel("I de Moran (bloques de 16 px)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_title("Agrupamiento espacial: 1 = valores muy agrupados, 0 = dispersos al azar",
                 loc="left", fontsize=10)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_NAC, ms=6, label="Nacional"),
                       Line2D([], [], marker="o", ls="", color=C_CCN, ms=6, label="CCN51"),
                       Line2D([], [], color=INK, lw=2, label="media del índice")],
              frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(salida)
    plt.close(fig)


if __name__ == "__main__":
    metodo = sys.argv[1] if len(sys.argv) > 1 else rutas.METODO_POR_DEFECTO
    df = pd.read_csv(rutas.tabla("metricas_completas", metodo))
    print(f"Generando figuras de metricas... (mascara: {metodo})")
    fig_medias_heatmap(df, rutas.figura("met_medias_heatmap", metodo))
    fig_medias_por_indice(df, rutas.figura("met_medias_por_indice", metodo))
    fig_cajas(df, rutas.figura("met_distribucion_cajas", metodo))
    fig_correlacion(rutas.figura("met_correlacion", metodo), metodo)
    fig_familias_indices(rutas.figura("met_familias_indices", metodo), metodo)
    fig_incidencia_severidad(rutas.figura("met_incidencia_severidad", metodo), metodo)
    fig_moran(df, rutas.figura("met_moran", metodo))
    for f in ["met_medias_heatmap", "met_medias_por_indice", "met_distribucion_cajas",
              "met_correlacion", "met_familias_indices",
              "met_incidencia_severidad", "met_moran"]:
        print(f"  {rutas.figura(f, metodo)}")
    print("Listo.")
