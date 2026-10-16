"""
10_explanatory_figure.py
========================
Didactic figure for the statistical annex: four concepts that are hard to
grasp in the abstract, shown with synthetic data where the difference is
seen immediately.

It does not use experiment data on purpose -- they are laboratory cases,
built so that each panel isolates ONE idea:

  1. mean vs median             why they do not give the same if there is a tail
  2. same mean, different SD    why the mean alone does not describe
  3. clustered vs scattered     what Moran's I measures
  4. incidence vs severity      two ways of having the same median

Output: outputs/<method>/figures/met_explanatory.png
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent))
import paths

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


def panel_mean_median(ax):
    d = np.concatenate([rng.normal(0.50, 0.05, 9000), rng.normal(0.20, 0.06, 1200)])
    ax.hist(d, bins=70, color=C_A, alpha=0.55, edgecolor="none")
    ax.axvline(np.median(d), color=INK, lw=2, label=f"median {np.median(d):.2f}")
    ax.axvline(d.mean(), color=C_B, lw=2, ls="--", label=f"mean {d.mean():.2f}")
    ax.set_title("1 · The tail drags the mean", loc="left")
    ax.set_xlabel("index value")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)   # room so the text does not cover the bars
    ax.text(0.02, 0.70, "a few bad leaves\nlower the mean, not the median",
            transform=ax.transAxes, fontsize=7.5, color=INK2, ha="left")


def panel_spread(ax):
    a = rng.normal(0.50, 0.03, 6000)
    b = rng.normal(0.50, 0.12, 6000)
    ax.hist(a, bins=60, color=C_A, alpha=0.6, edgecolor="none", label="SD = 0.03")
    ax.hist(b, bins=60, color=C_B, alpha=0.5, edgecolor="none", label="SD = 0.12")
    ax.axvline(0.50, color=INK, lw=2)
    ax.set_title("2 · Same mean, different plants", loc="left")
    ax.set_xlabel("index value")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.text(0.02, 0.70, "the mean does not tell\nthese two cases apart",
            transform=ax.transAxes, fontsize=7.5, color=INK2, ha="left")


def panel_moran(ax_a, ax_b):
    n = 60
    # clustered: smooth field -> low values form patches
    base = rng.normal(0, 1, (n, n))
    k = np.exp(-((np.arange(-6, 7) ** 2)[:, None] + (np.arange(-6, 7) ** 2)[None, :]) / 12)
    k /= k.sum()
    from scipy.signal import convolve2d
    clustered = convolve2d(base, k, mode="same", boundary="symm")
    scattered = rng.normal(0, 1, (n, n))
    for ax, m, title, sub in [(ax_a, clustered, "3 · Clustered", "Moran's I ≈ 0.8"),
                              (ax_b, scattered, "vs. scattered", "Moran's I ≈ 0.0")]:
        ax.imshow(m, cmap="RdYlGn", vmin=-2.2, vmax=2.2)
        ax.set_title(title, loc="left")
        ax.set_xlabel(sub, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax_a.text(0.5, -0.22, "same mean and same SD in both —\nonly HOW they are distributed changes",
              transform=ax_a.transAxes, fontsize=7.5, color=INK2, ha="center")


def panel_incidence(ax):
    threshold = 0.42
    little_heavy = np.concatenate([rng.normal(0.53, 0.04, 8800), rng.normal(0.22, 0.04, 1200)])
    much_mild = np.concatenate([rng.normal(0.56, 0.035, 6500), rng.normal(0.38, 0.04, 3500)])
    for d, c, lbl in [(little_heavy, C_A, "little surface, heavily affected"),
                      (much_mild, C_B, "much surface, mildly affected")]:
        ax.hist(d, bins=70, color=c, alpha=0.5, edgecolor="none",
                label=f"{lbl}\n(median {np.median(d):.2f})")
    ax.axvline(threshold, color=INK, lw=2, ls=":")
    ax.text(threshold, ax.get_ylim()[1] * 0.97, " threshold", fontsize=7.5, color=INK, va="top")
    ax.set_title("4 · Incidence and severity are not the same", loc="left")
    ax.set_xlabel("index value")
    ax.set_yticks([])
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")


if __name__ == "__main__":
    fig = plt.figure(figsize=(12.4, 6.6))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.28)
    panel_mean_median(fig.add_subplot(gs[0, 0]))
    panel_spread(fig.add_subplot(gs[0, 1]))
    panel_moran(fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3]))
    panel_incidence(fig.add_subplot(gs[1, 0:2]))

    ax = fig.add_subplot(gs[1, 2:4])
    ax.axis("off")
    ax.text(0, 1,
            "Practical rule for reading the annex\n\n"
            "•  The MEDIAN tells where the center is.\n"
            "•  The SD and the IQR tell how spread out the pixels are.\n"
            "•  The SKEWNESS tells towards which side the distribution stretches.\n"
            "•  MORAN'S I tells whether the low values are together or scattered.\n"
            "•  INCIDENCE and SEVERITY separate «how much surface»\n"
            "    from «how bad that surface is».\n\n"
            "None replaces the others: they describe different things\n"
            "of the same image.",
            transform=ax.transAxes, fontsize=9, color=INK, va="top", linespacing=1.6)

    fig.suptitle("What each metric measures — synthetic examples", fontsize=12, y=0.985, x=0.02, ha="left")
    method = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_METHOD
    fig.savefig(paths.figure("met_explanatory", method), bbox_inches="tight")
    plt.close(fig)
    print("met_explanatory.png")
