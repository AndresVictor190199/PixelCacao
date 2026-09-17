"""
10_figura_explicativa.py
=========================
Figura didactica para el anexo estadistico: cuatro conceptos que cuestan
entender en abstracto, mostrados con datos sinteticos donde la diferencia
se ve de inmediato.

No usa datos del experimento a proposito -- son casos de laboratorio,
construidos para que cada panel aisle UNA idea:

  1. media vs mediana        por que no dan lo mismo si hay cola
  2. misma media, otra SD    por que la media sola no describe
  3. agrupado vs disperso    lo que mide la I de Moran
  4. incidencia vs severidad dos formas de tener la misma mediana

Salida: salidas/met_explicativo.png
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent))
import rutas

C_A, C_B = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "axes.grid": True, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "figure.dpi": 160,
})

rng = np.random.default_rng(7)


def panel_media_mediana(ax):
    d = np.concatenate([rng.normal(0.50, 0.05, 9000), rng.normal(0.20, 0.06, 1200)])
    ax.hist(d, bins=70, color=C_A, alpha=0.55, edgecolor="none")
    ax.axvline(np.median(d), color=INK, lw=2, label=f"mediana {np.median(d):.2f}")
    ax.axvline(d.mean(), color=C_B, lw=2, ls="--", label=f"media {d.mean():.2f}")
    ax.set_title("1 · La cola arrastra a la media", loc="left")
    ax.set_xlabel("valor del índice")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)   # aire para que el texto no pise las barras
    ax.text(0.02, 0.70, "unas pocas hojas malas\nbajan la media, no la mediana",
            transform=ax.transAxes, fontsize=7.5, color=INK2, ha="left")


def panel_dispersion(ax):
    a = rng.normal(0.50, 0.03, 6000)
    b = rng.normal(0.50, 0.12, 6000)
    ax.hist(a, bins=60, color=C_A, alpha=0.6, edgecolor="none", label="SD = 0.03")
    ax.hist(b, bins=60, color=C_B, alpha=0.5, edgecolor="none", label="SD = 0.12")
    ax.axvline(0.50, color=INK, lw=2)
    ax.set_title("2 · Misma media, plantas distintas", loc="left")
    ax.set_xlabel("valor del índice")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.text(0.02, 0.70, "la media no distingue\nestos dos casos",
            transform=ax.transAxes, fontsize=7.5, color=INK2, ha="left")


def panel_moran(ax_a, ax_b):
    n = 60
    # agrupado: campo suave -> los valores bajos forman manchas
    base = rng.normal(0, 1, (n, n))
    k = np.exp(-((np.arange(-6, 7) ** 2)[:, None] + (np.arange(-6, 7) ** 2)[None, :]) / 12)
    k /= k.sum()
    from scipy.signal import convolve2d
    agr = convolve2d(base, k, mode="same", boundary="symm")
    disp = rng.normal(0, 1, (n, n))
    for ax, m, tit, sub in [(ax_a, agr, "3 · Agrupado", "I de Moran ≈ 0.8"),
                            (ax_b, disp, "vs. disperso", "I de Moran ≈ 0.0")]:
        ax.imshow(m, cmap="RdYlGn", vmin=-2.2, vmax=2.2)
        ax.set_title(tit, loc="left")
        ax.set_xlabel(sub, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax_a.text(0.5, -0.22, "misma media y misma SD en los dos —\nsolo cambia CÓMO se reparten",
              transform=ax_a.transAxes, fontsize=7.5, color=INK2, ha="center")


def panel_incidencia(ax):
    umbral = 0.42
    poca_muy = np.concatenate([rng.normal(0.53, 0.04, 8800), rng.normal(0.22, 0.04, 1200)])
    mucha_leve = np.concatenate([rng.normal(0.56, 0.035, 6500), rng.normal(0.38, 0.04, 3500)])
    for d, c, et in [(poca_muy, C_A, "poca superficie, muy afectada"),
                     (mucha_leve, C_B, "mucha superficie, poco afectada")]:
        ax.hist(d, bins=70, color=c, alpha=0.5, edgecolor="none",
                label=f"{et}\n(mediana {np.median(d):.2f})")
    ax.axvline(umbral, color=INK, lw=2, ls=":")
    ax.text(umbral, ax.get_ylim()[1] * 0.97, " umbral", fontsize=7.5, color=INK, va="top")
    ax.set_title("4 · Incidencia y severidad no son lo mismo", loc="left")
    ax.set_xlabel("valor del índice")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")


if __name__ == "__main__":
    fig = plt.figure(figsize=(12.4, 6.6))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.28)
    panel_media_mediana(fig.add_subplot(gs[0, 0]))
    panel_dispersion(fig.add_subplot(gs[0, 1]))
    panel_moran(fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3]))
    panel_incidencia(fig.add_subplot(gs[1, 0:2]))

    ax = fig.add_subplot(gs[1, 2:4])
    ax.axis("off")
    ax.text(0, 1,
            "Regla práctica para leer el anexo\n\n"
            "•  La MEDIANA dice dónde está el centro.\n"
            "•  La SD y el IQR dicen qué tan repartidos están los píxeles.\n"
            "•  La ASIMETRÍA dice hacia qué lado se estira la distribución.\n"
            "•  La I DE MORAN dice si lo bajo está junto o esparcido.\n"
            "•  INCIDENCIA y SEVERIDAD separan «cuánta superficie»\n"
            "    de «qué tan mal está esa superficie».\n\n"
            "Ninguna sustituye a las otras: describen cosas distintas\n"
            "de la misma imagen.",
            transform=ax.transAxes, fontsize=9, color=INK, va="top", linespacing=1.6)

    fig.suptitle("Qué mide cada métrica — ejemplos sintéticos", fontsize=12, y=0.985, x=0.02, ha="left")
    metodo = sys.argv[1] if len(sys.argv) > 1 else rutas.METODO_POR_DEFECTO
    fig.savefig(rutas.figura("met_explicativo", metodo), bbox_inches="tight")
    plt.close(fig)
    print("met_explicativo.png")
