"""
08_metric_figures.py
====================
Figures of the statistical metrics report. It consumes what
`07_full_metrics.py` left (CSV + paired pixel subsample); it does not read
the cubes again.

Outputs (in outputs/<method>/figures/):
    met_means_heatmap.png         mean of the 8 indices in the 24 captures
    met_means_by_index.png        mean +/- SD per capture, one panel per index
    met_distribution_boxes.png    box + whiskers + mean + min/max + outliers
    met_correlation.png           R^2 matrix between indices (pixel and capture)
    met_index_families.png        dendrogram of the indices by 1-R^2
    met_incidence_severity.png    incidence vs severity
    met_moran.png                 spatial autocorrelation

Palette: validated categorical blue/orange (the accents of the report fail
the separation checks as a data palette, see CLAUDE.md). The correlation
matrices use a single-hue sequential ramp, and the mean maps a diverging
one with gray in the center (it is a deviation from the mean of the index:
it has polarity).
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
import paths

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]
INDEX_ORDER = ["GNDVI", "NDVI", "NDRE", "CI_RE", "CI_green", "CVI", "RE_R", "MSR_RE"]
INDEX_LABEL = {"GNDVI": "GNDVI", "NDVI": "NDVI", "NDRE": "NDRE", "CI_RE": "CI$_{RE}$",
               "CI_green": "CI$_{green}$", "CVI": "CVI", "RE_R": "RE/R",
               "MSR_RE": "MSR$_{RE}$"}
VARIETY = {"plant_01": "Nacional", "plant_02": "Nacional", "plant_03": "Nacional",
           "plant_04": "Nacional", "plant_05": "Nacional",
           "plant_06": "CCN51", "plant_07": "CCN51", "plant_08": "CCN51"}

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

CAPTURES = [(p, v) for p in PLANTS for v in VISITS]
CAPTURE_LABEL = [f"{p.replace('plant_','pl')}·M{VISITS.index(v)+1}" for p, v in CAPTURES]


def _color(p):
    return C_NAC if VARIETY[p] == "Nacional" else C_CCN


# --------------------------------------------------------------------------

def fig_means_heatmap(df, output):
    """
    Mean of each index in each segmented image (24 x 8).

    Each index lives on a different scale (GNDVI ~0.5, CVI ~1.0, RE_R ~5),
    so the cell shows the standardized deviation from the mean of THAT
    index: how many SD above/below the average of the 24 captures. That
    makes the columns comparable. The raw number is in the CSV.
    """
    piv = df.pivot_table(index=["plant", "visit"], columns="vegetation_index", values="mean")
    piv = piv.reindex([(p, v) for p, v in CAPTURES])[INDEX_ORDER]
    z = (piv - piv.mean()) / piv.std()

    fig, ax = plt.subplots(figsize=(8.2, 8.6))
    im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(INDEX_ORDER)))
    ax.set_xticklabels([INDEX_LABEL[i] for i in INDEX_ORDER], rotation=35, ha="right")
    ax.set_yticks(range(len(CAPTURES)))
    ax.set_yticklabels(CAPTURE_LABEL, fontsize=7)
    for lbl, (p, _) in zip(ax.get_yticklabels(), CAPTURES):
        lbl.set_color(_color(p))
    for i in range(len(CAPTURES)):
        for j, ind in enumerate(INDEX_ORDER):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}",
                    ha="center", va="center", fontsize=6,
                    color="white" if abs(z.values[i, j]) > 1.6 else INK2)
    ax.set_xticks(np.arange(-.5, len(INDEX_ORDER)), minor=True)
    ax.set_yticks(np.arange(-.5, len(CAPTURES)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.45, pad=0.02)
    cb.set_label("standard deviations from the mean of the index", fontsize=8)
    ax.set_title("Mean of each index in each segmented image\n"
                 "(number = real value; color = relative position within the index)",
                 loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def fig_means_by_index(df, output):
    """Mean +/- 1 SD of the pixels of each capture, one panel per index."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for ax, ind in zip(axes.ravel(), INDEX_ORDER):
        sub = df[df["vegetation_index"] == ind]
        for k, (p, v) in enumerate(CAPTURES):
            r = sub[(sub.plant == p) & (sub.visit == v)].iloc[0]
            ax.errorbar(k, r["mean"], yerr=r["sd"], fmt="o", ms=3.2,
                        color=_color(p), ecolor=_color(p), elinewidth=0.9,
                        alpha=0.85, capsize=0)
        ax.set_title(INDEX_LABEL[ind], loc="left")
        ax.set_xticks([1 + 3 * i for i in range(8)])
        ax.set_xticklabels([p.replace("plant_", "") for p in PLANTS], fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelsize=7.5)
    axes[0, 0].set_ylabel("mean ± 1 SD of pixels")
    axes[1, 0].set_ylabel("mean ± 1 SD of pixels")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C_NAC, ms=5, label="Nacional"),
                        Line2D([], [], marker="o", ls="", color=C_CCN, ms=5, label="CCN51")],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Mean per capture — 3 points per plant (one per mission). "
                 "The bar is the spread WITHIN the image, not the error of the mean.",
                 fontsize=10, y=0.99)
    fig.tight_layout(rect=[0, 0.045, 1, 0.955])
    fig.savefig(output)
    plt.close(fig)


def fig_boxes(df, output, indices=("GNDVI", "NDVI", "CI_RE")):
    """
    Box + whiskers built from the already computed statistics.

    It is drawn by hand (not with boxplot()) because marking the real
    fliers would mean painting hundreds of thousands of points per box.
    Instead: box = Q1..Q3, line = median, diamond = mean, whiskers = Tukey
    fences, thin bars = real min and max, and the % of outliers goes as
    text.
    """
    fig, axes = plt.subplots(len(indices), 1, figsize=(11.5, 3.05 * len(indices)))
    for ax, ind in zip(np.atleast_1d(axes), indices):
        sub = df[df["vegetation_index"] == ind].set_index(["plant", "visit"])
        for k, (p, v) in enumerate(CAPTURES):
            r = sub.loc[(p, v)]
            c = _color(p)
            ax.add_patch(plt.Rectangle((k - 0.30, r.p25), 0.60, r.p75 - r.p25,
                                       facecolor=c, alpha=0.35, edgecolor=c, lw=1))
            ax.plot([k - 0.30, k + 0.30], [r["median"]] * 2, color=c, lw=1.8)
            ax.plot([k, k], [max(r.low_outlier_fence, r["min"]), r.p25], color=c, lw=0.9)
            ax.plot([k, k], [r.p75, min(r.high_outlier_fence, r["max"])], color=c, lw=0.9)
            ax.plot([k], [r["mean"]], marker="D", ms=3.6, color=INK, zorder=4)
            ax.plot([k - 0.14, k + 0.14], [r["min"]] * 2, color=MUTED, lw=0.8)
            ax.plot([k - 0.14, k + 0.14], [r["max"]] * 2, color=MUTED, lw=0.8)
        ax.set_ylabel(INDEX_LABEL[ind])
        ax.set_xticks(range(len(CAPTURES)))
        ax.set_xticklabels(CAPTURE_LABEL, rotation=90, fontsize=6.5)
        ax.grid(axis="x", visible=False)
        pct = df[df["vegetation_index"] == ind].pct_outliers.mean()
        ax.set_title(f"{INDEX_LABEL[ind]} — Tukey outliers: {pct:.1f}% of the pixels on average",
                     loc="left", fontsize=9.5)
    fig.legend(handles=[
        Line2D([], [], marker="D", ls="", color=INK, ms=5, label="mean"),
        Line2D([], [], color=INK2, lw=1.8, label="median"),
        Line2D([], [], color=MUTED, lw=0.9, label="whisker = Tukey fence · thin bar = real min/max"),
    ], loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(output)
    plt.close(fig)


def fig_correlation(output, method=None):
    """R^2 matrix between indices, at pixel level and at capture level."""
    method = method or paths.DEFAULT_METHOD
    r2px = pd.read_csv(paths.table("pixel_correlation", method), index_col=0).loc[INDEX_ORDER, INDEX_ORDER]
    r2cp = pd.read_csv(paths.table("capture_correlation", method), index_col=0).loc[INDEX_ORDER, INDEX_ORDER]

    # the n of pixels is read from the sample npz, not written by hand: it
    # changes with the mask method (867 thousand with the spectral, 664
    # thousand with ExG)
    z = np.load(paths.tables(method) / "_pixel_sample.npz")
    n_px = sum(z[k].shape[0] for k in z.files if k != "order")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    for ax, M, title in zip(axes, [r2px, r2cp],
                            [f"Pixel level ({n_px:,} paired pixels)".replace(",", " "),
                             "Capture level (24 means)"]):
        im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(INDEX_ORDER)))
        ax.set_xticklabels([INDEX_LABEL[i] for i in INDEX_ORDER], rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(INDEX_ORDER)))
        ax.set_yticklabels([INDEX_LABEL[i] for i in INDEX_ORDER], fontsize=8)
        for i in range(len(INDEX_ORDER)):
            for j in range(len(INDEX_ORDER)):
                v = M.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 else INK2)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(np.arange(-.5, len(INDEX_ORDER)), minor=True)
        ax.set_yticks(np.arange(-.5, len(INDEX_ORDER)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.4)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, label="R²")
    fig.suptitle("Cross-correlation between indices — R² (proportion of shared variance)",
                 fontsize=11, y=0.98, x=0.02, ha="left")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def fig_index_families(output, method=None):
    """
    Groups the 8 indices by what they MEASURE, not by what they are called.

    It is grouped with average linkage on the distance 1 - R^2 at pixel
    level. The question it answers: if two indices share 95 % of their
    variance, computing both adds nothing that one alone does not add.
    Conversely, two indices with R^2 close to 0 are INDEPENDENT axes of
    information -- losing one is not compensated by the other.

    Left panel: dendrogram (what joins with what, and at what height).
    Right panel: the same matrix reordered by family, with the boxes
    drawn. The block structure that appears on the diagonal IS the result:
    8 columns, ~4 blocks.
    """
    from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
    from scipy.spatial.distance import squareform

    method = method or paths.DEFAULT_METHOD
    R2 = pd.read_csv(paths.table("pixel_correlation", method),
                     index_col=0).loc[INDEX_ORDER, INDEX_ORDER]
    D = 1 - R2.values
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2                      # symmetrizes the numerical noise
    Z = linkage(squareform(D, checks=False), "average")
    groups = fcluster(Z, 4, "maxclust")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4),
                                   gridspec_kw={"width_ratios": [1, 1.25]})

    dn = dendrogram(Z, labels=[INDEX_LABEL[i] for i in INDEX_ORDER], ax=ax1,
                    color_threshold=0.55, above_threshold_color="#a8a69e",
                    orientation="left")
    ax1.set_xlabel("distance  =  1 − R²   (0 = they measure the same)")
    ax1.axvline(0.55, color=C_CCN, ls="--", lw=1.2)
    ax1.text(0.55, ax1.get_ylim()[1] * 0.99, " cut used\n for the families",
             color=C_CCN, fontsize=7.5, va="top")
    ax1.set_title("Which indices measure the same", loc="left", fontsize=10.5)
    ax1.grid(axis="y", visible=False)
    ax1.spines[["top", "right", "left"]].set_visible(False)

    # matrix reordered according to the dendrogram, with boxes per family
    order = [INDEX_ORDER[i] for i in dn["leaves"]][::-1]
    M = R2.loc[order, order]
    im = ax2.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            v = M.values[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if v > 0.55 else INK2)
    g_ord = [groups[INDEX_ORDER.index(n)] for n in order]
    start = 0
    for k in range(1, len(g_ord) + 1):
        if k == len(g_ord) or g_ord[k] != g_ord[start]:
            ax2.add_patch(plt.Rectangle((start - .5, start - .5), k - start, k - start,
                                        fill=False, edgecolor=C_CCN, linewidth=2.4))
            start = k
    ax2.set_xticks(range(8)); ax2.set_yticks(range(8))
    ax2.set_xticklabels([INDEX_LABEL[n] for n in order], rotation=40, ha="right", fontsize=8)
    ax2.set_yticklabels([INDEX_LABEL[n] for n in order], fontsize=8)
    ax2.set_title("The same matrix, reordered by family", loc="left", fontsize=10.5)
    ax2.grid(visible=False)
    fig.colorbar(im, ax=ax2, shrink=0.72, pad=0.02, label="R²")

    fig.suptitle("The 8 indices are really ~4 different measurements",
                 fontsize=12, y=1.0, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def fig_incidence_severity(output, method=None):
    """
    Incidence vs severity. The point of separating them: the median mixes
    them.

    Two plants with the same median can have little surface heavily
    affected (high severity, low incidence) or a lot of surface slightly
    affected (the opposite). Here they show up as different positions in
    the plane.
    """
    d = pd.read_csv(paths.table("incidence_severity", method or paths.DEFAULT_METHOD))
    d = d[d["vegetation_index"] == "GNDVI"]
    avg = d.groupby(["plant", "variety", "dose_ug_L"])[
        ["incidence_pct", "severity_pct"]].mean().reset_index()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6),
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    for var, c in [("Nacional", C_NAC), ("CCN51", C_CCN)]:
        s = avg[avg.variety == var]
        ax.scatter(s.incidence_pct, s.severity_pct, s=40 + 55 * s.dose_ug_L,
                   color=c, alpha=0.8, edgecolor=SURFACE, linewidth=1.4, label=var)
        for r in s.itertuples():
            ax.annotate(f"{r.plant.replace('plant_','')} · {r.dose_ug_L:g}",
                        (r.incidence_pct, r.severity_pct),
                        textcoords="offset points", xytext=(9, -3), fontsize=7.5, color=MUTED)
    ax.set_xlabel("incidence (% of pixels below the control threshold)")
    ax.set_ylabel("severity (% below the threshold)")
    ax.set_title("Incidence and severity are different axes\n(point size = dose)",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    for var, c in [("Nacional", C_NAC), ("CCN51", C_CCN)]:
        s = d[d.variety == var]
        for p, sp in s.groupby("plant"):
            sp = sp.sort_values("visit")
            ax2.plot(range(3), sp.incidence_pct, marker="o", ms=4, lw=1.3,
                     color=c, alpha=0.75)
            ax2.annotate(p.replace("plant_", ""), (2, sp.incidence_pct.iloc[-1]),
                         textcoords="offset points", xytext=(5, -2), fontsize=7, color=MUTED)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([f"Mission {i+1}" for i in range(3)])
    ax2.set_ylabel("incidence (%)")
    ax2.set_title("Incidence per mission", loc="left", fontsize=10)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def fig_moran(df, output):
    """Moran's I: how much the index values cluster spatially."""
    sub = df[df["vegetation_index"].isin(["GNDVI", "NDVI", "CI_RE"])].dropna(subset=["moran_i"])
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    for j, ind in enumerate(["GNDVI", "NDVI", "CI_RE"]):
        s = sub[sub["vegetation_index"] == ind]
        x = np.full(len(s), j) + np.linspace(-0.2, 0.2, len(s))
        ax.scatter(x, s.moran_i, s=34,
                   c=[_color(p) for p in s.plant],
                   edgecolor=SURFACE, linewidth=1.1, zorder=3)
        ax.plot([j - 0.32, j + 0.32], [s.moran_i.mean()] * 2, color=INK, lw=2, zorder=4)
    ax.axhline(0, color="#c3c2b7", lw=1.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["GNDVI", "NDVI", "CI$_{RE}$"])
    ax.set_ylabel("Moran's I (blocks of 16 px)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_title("Spatial clustering: 1 = highly clustered values, 0 = randomly scattered",
                 loc="left", fontsize=10)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_NAC, ms=6, label="Nacional"),
                       Line2D([], [], marker="o", ls="", color=C_CCN, ms=6, label="CCN51"),
                       Line2D([], [], color=INK, lw=2, label="index mean")],
              frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_METHOD
    df = pd.read_csv(paths.table("full_metrics", method))
    print(f"Generating metric figures... (mask: {method})")
    fig_means_heatmap(df, paths.figure("met_means_heatmap", method))
    fig_means_by_index(df, paths.figure("met_means_by_index", method))
    fig_boxes(df, paths.figure("met_distribution_boxes", method))
    fig_correlation(paths.figure("met_correlation", method), method)
    fig_index_families(paths.figure("met_index_families", method), method)
    fig_incidence_severity(paths.figure("met_incidence_severity", method), method)
    fig_moran(df, paths.figure("met_moran", method))
    for f in ["met_means_heatmap", "met_means_by_index", "met_distribution_boxes",
              "met_correlation", "met_index_families",
              "met_incidence_severity", "met_moran"]:
        print(f"  {paths.figure(f, method)}")
    print("Done.")
