"""
17_mission_descriptives.py
==========================
FULL descriptive statistics per plant and per mission, heatmaps of mean
and median, and variation of the indices between missions.

WHY IT EXISTS
-------------
The technical report gave the GNDVI median per mission but, for NDVI and
CI_RE, only a GLOBAL average of the three missions -- precisely the
temporal dimension was lost. And no table showed spread per capture.
Victor asked (16th round), for each plant and each mission: mean, median,
minimum, maximum, range, standard deviation and variance; heatmaps also
for the mean; and a way to see how much each index varied from one
mission to another.

WHERE THE NUMBERS COME FROM
---------------------------
Directly from the `_px.npy` saved by `05_batch_indices.py`: ALL the leaf
pixels of the production mask of that capture, without subsampling. It is
the same population that produces `master_indices.csv`; the script checks
it (the median computed here has to match the one in the CSV) and aborts
if it does not match.

ON MINIMUM, MAXIMUM AND RANGE -- they are reported, with a warning
-----------------------------------------------------------------
They are requested and delivered, but in this dataset they do NOT describe
the leaf: they are set by a few edge pixels or pixels with an almost-zero
denominator. Measured example, plant_01/M1, GNDVI: minimum -0.19 and
maximum 0.97, while the central 98 % of the pixels lives between 0.19
(p01) and 0.77 (p99). In CI_RE the maximum reaches 9.33 with p99 = 2.79.
That is why each table also carries p01 and p99, and the text of the
report recommends reading the amplitude with those two.

VARIATION BETWEEN MISSIONS -- two versions, and why both are needed
-------------------------------------------------------------------
    raw delta        d(Ma->Mb) = x_Mb - x_Ma
    relative delta   d_rel     = d(Ma->Mb) - average of d over the 8 plants

The raw one literally answers "how much it changed". But 45 % of the
variance of GNDVI is a mission effect (illumination common to the 8
plants, without a calibration panel): between M1 and M2 ALL of them rise.
With the raw delta that common rise hides the differences between plants.
The relative one subtracts the average change of the session and leaves
only what each plant changed differently from the others -- it is the one
that serves to compare plants with each other.

Use:
    python 17_mission_descriptives.py          # default method (exg)
    python 17_mission_descriptives.py sam2

Outputs (in outputs/<method>/):
    tables/mission_descriptives.csv          24 captures x 3 indices, all the statistics
    tables/mission_variation.csv             raw and relative delta per plant and transition
    tables/latex/descriptives_<IND>.tex      tables ready for \\input in the report
    figures/heatmap_mean_median_<IND>.png    GNDVI, NDVI, CI_RE
    figures/mission_variation_<IND>.png      GNDVI, NDVI (the chosen indices)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import palette
import paths

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]
MISSION = {v: i + 1 for i, v in enumerate(VISITS)}
DOSE = {"plant_01": 0.0, "plant_02": 0.5, "plant_03": 1.0, "plant_04": 1.5,
        "plant_05": 3.0, "plant_06": 0.0, "plant_07": 1.5, "plant_08": 3.0}
VARIETY = {p: ("Nacional" if int(p[-2:]) <= 5 else "CCN51") for p in PLANTS}

TABLE_INDICES = ["GNDVI", "NDVI", "CI_RE"]
CHOSEN_INDICES = ["GNDVI", "NDVI"]      # CI_RE excluded from inference (RE saturation)
TRANSITIONS = [(1, 2), (2, 3), (1, 3)]
METHOD_NAME = {"exg": "ExG", "sam2": "SAM2", "spectral": "spectral"}
MISSION_LABEL = {1: "M1\n07-06", 2: "M2\n07-14", 3: "M3\n07-20"}


def plant_label(p):
    abbrev = "Nac" if VARIETY[p] == "Nacional" else "CCN51"
    dose = "control" if DOSE[p] == 0 else f"{DOSE[p]:g} mg/L"
    return f"{p.replace('plant_', 'P')} · {abbrev} · {dose}"


# --------------------------------------------------------------------------
# CALCULATION
# --------------------------------------------------------------------------

def descriptives(method):
    rows = []
    for plant in PLANTS:
        for visit in VISITS:
            for ind in TABLE_INDICES:
                a = np.load(paths.px(plant, visit, ind, method))
                a = a[np.isfinite(a)].astype(np.float64)
                p01, med, p99 = np.percentile(a, [1, 50, 99])
                rows.append({
                    "plant": plant, "visit": visit, "mission": MISSION[visit],
                    "variety": VARIETY[plant], "dose_ug_L": DOSE[plant],
                    "vegetation_index": ind, "n_pixels": a.size,
                    "mean": a.mean(), "median": med,
                    "minimum": a.min(), "maximum": a.max(), "range": a.max() - a.min(),
                    "sd": a.std(ddof=1), "variance": a.var(ddof=1),
                    "p01": p01, "p99": p99, "range_p01_p99": p99 - p01,
                })
    return pd.DataFrame(rows)


def check_against_master(df, method):
    """The median here must be that of master_indices.csv. If not, something read another population."""
    im = pd.read_csv(paths.table("master_indices", method))
    worst = 0.0
    for ind in TABLE_INDICES:
        a = df[df["vegetation_index"] == ind].set_index(["plant", "visit"])["median"]
        b = im.set_index(["plant", "visit"])[f"{ind}_median"]
        worst = max(worst, float((a - b.reindex(a.index)).abs().max()))
    if worst > 1e-9:
        raise RuntimeError(f"the median does not match master_indices.csv (max diff {worst:.2e})")
    print(f"  checked against master_indices.csv: maximum difference {worst:.1e}")


def variations(df):
    """Raw and relative delta (subtracting the mean delta of the 8 plants)."""
    rows = []
    for ind in CHOSEN_INDICES:
        d = df[df["vegetation_index"] == ind]
        for stat in ("mean", "median"):
            t = d.pivot(index="plant", columns="mission", values=stat)
            for a, b in TRANSITIONS:
                delta = t[b] - t[a]
                common = delta.mean()
                for p in PLANTS:
                    rows.append({
                        "vegetation_index": ind, "statistic": stat, "transition": f"M{a}->M{b}",
                        "plant": p, "variety": VARIETY[p], "dose_ug_L": DOSE[p],
                        "initial_value": t.loc[p, a], "final_value": t.loc[p, b],
                        "delta": delta[p], "delta_pct": 100 * delta[p] / t.loc[p, a],
                        "common_delta_8_plants": common, "relative_delta": delta[p] - common,
                    })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# FIGURES
# --------------------------------------------------------------------------

def _cells(ax, M, cmap, vmin, vmax, fmt, row_labels, col_labels, separate_at=None,
           signed=False, fontsize=10.5):
    """Annotated heatmap. 1.5 px separation in the surface color between cells."""
    im = ax.pcolormesh(M, cmap=cmap, vmin=vmin, vmax=vmax,
                       edgecolors=palette.SURFACE, linewidth=1.5)
    # with sharey=True the axis is SHARED: inverting it in each panel inverts
    # it twice and plant_01 ends up at the bottom. Only if it is not already.
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            rgba = cmap((v - vmin) / (vmax - vmin + 1e-12))
            txt = (f"{v:+.4f}" if signed else f"{v:.4f}")
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center",
                    fontsize=fontsize, color=palette.text_color(rgba))
    ax.set_xticks(np.arange(M.shape[1]) + 0.5)
    ax.set_xticklabels(col_labels, fontsize=10.5)
    ax.set_yticks(np.arange(M.shape[0]) + 0.5)
    ax.set_yticklabels(row_labels, fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if separate_at is not None:
        ax.axhline(separate_at, color=palette.INK, linewidth=1.6)
    return im


def fig_heatmap_mean_median(df, ind, method):
    """
    Mean and median side by side with ONE shared scale.

    The scale is common to both panels on purpose: that way it can be seen
    that the mean stays systematically below the median (distribution with
    a tail towards low values), something two independent scales would
    hide. The color range goes from the REAL minimum to the maximum of the
    48 cells, so the whole ramp is spent on the differences that exist.
    """
    d = df[df["vegetation_index"] == ind]
    tables = {stat: d.pivot(index="plant", columns="mission", values=stat).loc[PLANTS]
              for stat in ("mean", "median")}
    vmin = min(t.values.min() for t in tables.values())
    vmax = max(t.values.max() for t in tables.values())

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.4), sharey=True)
    for ax, stat in zip(axes, ("mean", "median")):
        im = _cells(ax, tables[stat].values, palette.SEQUENTIAL, vmin, vmax, "%.4f",
                    [plant_label(p) for p in PLANTS],
                    [MISSION_LABEL[m] for m in (1, 2, 3)], separate_at=5)
        ax.set_title(stat.capitalize(), fontsize=12.5, loc="left", color=palette.INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    cb.set_label(f"{ind.replace('_RE', ' RE')}  (scale {vmin:.4f} – {vmax:.4f})", fontsize=10.5)
    cb.outline.set_visible(False)

    note = ("  ·  not usable for inference: RE saturation" if ind == "CI_RE" else "")
    fig.suptitle(f"{ind} — mean and median per plant and mission ({METHOD_NAME[method]} mask)\n"
                 f"Nacional above · CCN51 below the line{note}",
                 fontsize=12.5, x=0.01, ha="left", y=1.02, color=palette.INK)
    output = paths.figure(f"heatmap_mean_median_{ind}", method)
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=palette.SURFACE)
    plt.close(fig)
    print(f"  {output.name}")


def fig_variation(var, ind, method):
    """
    2x2: top row raw delta, bottom row relative delta; columns mean and
    median. Symmetric diverging scale per row (the raw and the relative
    deltas have different magnitudes and must not share a scale).
    """
    v = var[var["vegetation_index"] == ind]
    col_labels = ["M1→M2", "M2→M3", "M1→M3"]
    trans = ["M1->M2", "M2->M3", "M1->M3"]

    def matrix(stat, field, with_average):
        t = v[v.statistic == stat].pivot(index="plant", columns="transition",
                                         values=field).loc[PLANTS, trans]
        M = t.values
        if with_average:
            common = v[v.statistic == stat].groupby("transition") \
                      .common_delta_8_plants.first().loc[trans].values
            M = np.vstack([M, common])
        return M

    raw = {s: matrix(s, "delta", True) for s in ("mean", "median")}
    relative = {s: matrix(s, "relative_delta", False) for s in ("mean", "median")}
    lim_r = max(np.abs(m).max() for m in raw.values())
    lim_rel = max(np.abs(m).max() for m in relative.values())

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 10.8),
                             gridspec_kw={"height_ratios": [9, 8], "hspace": 0.32})
    labels_raw = [plant_label(p) for p in PLANTS] + ["Average of the 8"]
    labels_rel = [plant_label(p) for p in PLANTS]

    for j, stat in enumerate(("mean", "median")):
        im_raw = _cells(axes[0, j], raw[stat], palette.DIVERGING, -lim_r, lim_r, None,
                        labels_raw if j == 0 else [""] * len(labels_raw), col_labels,
                        separate_at=5, signed=True)
        axes[0, j].axhline(8, color=palette.INK, linewidth=1.6)
        axes[0, j].set_title(f"Raw Δ — {stat}", fontsize=12.5, loc="left")

        im_rel = _cells(axes[1, j], relative[stat], palette.DIVERGING, -lim_rel, lim_rel, None,
                        labels_rel if j == 0 else [""] * len(labels_rel), col_labels,
                        separate_at=5, signed=True)
        axes[1, j].set_title(f"Relative Δ — {stat}", fontsize=12.5, loc="left")

    for im, row, lim in ((im_raw, 0, lim_r), (im_rel, 1, lim_rel)):
        cb = fig.colorbar(im, ax=axes[row, :], shrink=0.9, pad=0.02)
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%+.3f"))
        cb.set_label("blue = increases · red = decreases", fontsize=10.5)
        cb.outline.set_visible(False)

    fig.suptitle(
        f"{ind} — variation between missions ({METHOD_NAME[method]} mask)\n"
        "top: raw change (includes the common illumination) · "
        "bottom: change relative to the session",
        fontsize=12.5, x=0.01, ha="left", y=0.995)
    output = paths.figure(f"mission_variation_{ind}", method)
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=palette.SURFACE)
    plt.close(fig)
    print(f"  {output.name}")


# --------------------------------------------------------------------------
# LaTeX
# --------------------------------------------------------------------------

def _num(v):
    s = f"{v:.4f}"
    return f"$-${s[1:]}" if v < 0 else s


def latex_table(df, ind, method):
    """longtable grouped by plant. The numbers are written from the CSV, never by hand."""
    name = {"GNDVI": "GNDVI", "NDVI": "NDVI", "CI_RE": r"CI\textsubscript{RE}"}[ind]
    d = df[df["vegetation_index"] == ind].set_index(["plant", "mission"])
    cols = ["mean", "median", "minimum", "maximum", "range", "sd", "variance", "p01", "p99"]

    L = [r"{\scriptsize",
         r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{longtable}{llrrrrrrrrr}",
         rf"\caption{{Descriptive statistics of {name} per experimental unit and mission, "
         rf"over all the pixels of the {METHOD_NAME[method]} production mask.}}"
         rf"\label{{tab:desc_{ind.lower()}}}\\",
         r"\toprule",
         # headers on two lines: on a single one, "Robust extremes" is wider
         # than its two columns and LaTeX widens p99 to make it fit.
         r" & & \multicolumn{2}{c}{\textbf{\shortstack{Central\\tendency}}} & "
         r"\multicolumn{5}{c}{\textbf{\shortstack{Spread\\(absolute extremes)}}} & "
         r"\multicolumn{2}{c}{\textbf{\shortstack{Robust\\extremes}}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(lr){10-11}",
         r"\textbf{Unit} & \textbf{M} & \textbf{Mean} & \textbf{Median} & "
         r"\textbf{Min} & \textbf{Max} & \textbf{Range} & \textbf{SD} & \textbf{Var.} & "
         r"\textbf{p01} & \textbf{p99} \\",
         r"\midrule", r"\endfirsthead",
         rf"\multicolumn{{11}}{{l}}{{\textit{{Continuation of Table~\ref{{tab:desc_{ind.lower()}}}}}}}\\",
         r"\toprule",
         r"\textbf{Unit} & \textbf{M} & \textbf{Mean} & \textbf{Median} & "
         r"\textbf{Min} & \textbf{Max} & \textbf{Range} & \textbf{SD} & \textbf{Var.} & "
         r"\textbf{p01} & \textbf{p99} \\",
         r"\midrule", r"\endhead",
         r"\bottomrule", r"\endfoot"]
    for k, p in enumerate(PLANTS):
        label = p.replace("_", r"\_")
        for m in (1, 2, 3):
            row = d.loc[(p, m)]
            plant_cell = rf"\multirow{{3}}{{*}}{{{label}}}" if m == 1 else ""
            # "\\*" in longtable forbids a page break after the row: the three
            # missions of a plant are never split across pages.
            row_end = r" \\*" if m < 3 else r" \\"
            L.append(f"{plant_cell} & M{m} & " + " & ".join(_num(row[c]) for c in cols) + row_end)
        if k < len(PLANTS) - 1:
            L.append(r"\midrule[1.1pt]" if p == "plant_05" else r"\midrule")
    L += [r"\end{longtable}", r"}"]

    folder = paths.tables(method) / "latex"
    folder.mkdir(exist_ok=True)
    output = folder / f"descriptives_{ind}.tex"
    output.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"  latex/{output.name}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_METHOD
    print(f"Descriptives per plant and mission  (mask: {method})\n")

    df = descriptives(method)
    check_against_master(df, method)
    df.to_csv(paths.table("mission_descriptives", method), index=False)
    var = variations(df)
    var.to_csv(paths.table("mission_variation", method), index=False)
    print(f"  mission_descriptives.csv ({len(df)} rows), mission_variation.csv ({len(var)} rows)")

    print("\nFigures and LaTeX tables...")
    for ind in TABLE_INDICES:
        fig_heatmap_mean_median(df, ind, method)
        latex_table(df, ind, method)
    for ind in CHOSEN_INDICES:
        fig_variation(var, ind, method)

    print("\n--- mean vs median (average of the 24 captures) ---")
    print(df.groupby("vegetation_index")[["mean", "median", "sd", "range", "range_p01_p99"]]
            .mean().round(4).to_string())

    print("\n--- delta common to the 8 plants (illumination + shared change) ---")
    print(var.groupby(["vegetation_index", "statistic", "transition"]).common_delta_8_plants
             .first().round(4).unstack().to_string())

    print("\n--- relative delta: plants furthest from the common change ---")
    for ind in CHOSEN_INDICES:
        s = var[(var["vegetation_index"] == ind) & (var.statistic == "median")]
        for t in ("M1->M2", "M2->M3", "M1->M3"):
            u = s[s.transition == t].sort_values("relative_delta")
            print(f"  {ind} {t}: most negative {u.iloc[0].plant} {u.iloc[0].relative_delta:+.4f} | "
                  f"most positive {u.iloc[-1].plant} {u.iloc[-1].relative_delta:+.4f}")
