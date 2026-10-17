"""
23_color_range_analysis.py
==========================
INDEPENDENT script: chromatic range analysis (yellow -> brown spectrum and
dominant colors) of the DAMAGED pixels of each plant, for the whole leaf
(global severity) and for each quadrant Q1-Q4 of the quartering.

It does NOT modify scripts 19-22 and it does not overwrite any of their
outputs. Script 20 is imported READ ONLY (the same way 20 imports 19) and
its functions are reused as they are, so the base calculation is the one of
the severity baseline:

  * mask            : `.npz` layer `prod_sam2`, RGB registered to the MS frame
                      (M4: native RGB), uniform rarefaction per group
                      (`prepare_capture`, `rarefy`, `target_n_per_group`)
  * baseline        : centroids CIELAB of the M1 of EACH plant
                      (`extract_plant_baseline`)
  * classification : closest centroid, Delta E 1976 (`classify`) into healthy /
                      chlorosis / necrosis
  * quartering      : cross through the centroid of the evaluated mask
                      (`quartering`, same partition rule)

Before drawing anything, the global severity and the counts of Q1-Q4 of every
capture are compared with the tables of script 20; if one number differs the
script stops.

WHAT IT ADDS
------------
1. SPECTRUM BAR (per capture, global and per quadrant). The axis is COMMON
   and FIXED for every plant: it goes from the YELLOW of chlorosis
   (235, 205, 40) to the BROWN of necrosis (135, 72, 30), the class colors
   that script 20 uses to draw (`S20.CLASS_COLOR`); the bar is drawn by
   interpolating them linearly in CIELAB. The POSITION of each damaged pixel
   is measured by its HUE (CIELAB angle h_ab), not by projecting its color:
   t = (h_yellow - h) / (h_yellow - h_brown) clipped to [0, 1], with
   h_yellow ~ 93.6 deg (t = 0) and h_brown ~ 56.6 deg (t = 1). The hue does not
   depend on how dark the pixel is, so a dark brown and a bright orange of the
   same hue get the same t. Pixels with no meaningful hue on this axis
   (chroma C*ab < 10, or hue more than 25 deg beyond an end: grays, deep
   shadow, the blue of the tarp, pure greens) are "off the axis": t = NaN,
   painted blue-gray, left out of the density, median and quartiles, and
   counted apart (`Off_Axis_*` columns). The figure shows the plant with
   its damaged pixels painted with the color of their position, the bar, and
   the distribution of the pixels along it (density, median and quartiles).
2. DOMINANT COLORS (per capture, global and per quadrant). K-means (K = 6,
   CIELAB, fixed seed) on the damaged pixels. Each bar is painted with the
   exact HEX color of its cluster and its height is the % of damaged pixels
   it represents. The clusters are ordered along the yellow -> brown axis.

OUTPUTS (all in outputs/color_palette_analysis/)
------------------------------------------------
  global/<group>/<mask_XX>/<capture>_palette_global.png
  quartering/<group>/<mask_XX>/<capture>_Q1_palette.png ... Q4
  tables/<group>/dominant_colors_global.csv
  tables/<group>/dominant_colors_quartering.csv
  tables/<group>/spectrum_position.csv

WHY A FIXED AXIS (and not the baseline centroids of each plant)
---------------------------------------------------------------
A first version used the yellow and brown centroids of the M1 baseline of each
plant as the ends. In several plants the "brown" centroid turned out to be
blue-gray or almost black (its M1 has little necrotic tissue and the residual
group is dominated by shadow or tarp), so the bar did not go to brown and the
brown tissue of M4 piled up at t = 0. With a fixed axis the position t means
the same in every plant, so it can be compared between plants and missions.
A second version projected the pixel color on the segment yellow -> brown in
CIELAB; almost all of that segment is lightness (L* 82 -> 38), so the real
damaged pixels, darker than the fixed brown, overshot the end and piled up at
t = 100 % (median 100 % in M1 and M2). Measuring by hue removes that
dependence on darkness.

LIMITATION, read before quoting a number
----------------------------------------
The classification (healthy / chlorosis / necrosis) is still the one of
script 20, with the baseline centroids of each plant; only the position along
the bar is measured, on the fixed axis and by hue. A pixel that script 20 calls
"necrosis" can be off the axis (tarp or shadow edges are blue, not brown): the
`Off_Axis_pct_of_Damaged` column says how many, and they do not enter the
median. The hue of dark or desaturated pixels is noisy, which is why the chroma
threshold exists; the thresholds (`CHROMA_MIN`, `HUE_MARGIN`) are a design choice
of this script, not a measurement.

Use (from pipeline/):
    python 23_color_range_analysis.py
    python 23_color_range_analysis.py --layer prod_exg
"""
import argparse
import importlib.util
import sys
import zlib
from collections import OrderedDict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths  # only to READ where the folders are


def _import(path, name):
    """Loads a numbered script as a module (read only: its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S20 = _import(BASE / "20_baseline_severity.py", "s20")

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
OUTPUT_FOLDER = paths.OUTPUTS / "color_palette_analysis"
GLOBAL_FOLDER = OUTPUT_FOLDER / "global"
QUARTERING_FOLDER = OUTPUT_FOLDER / "quartering"
TABLES_FOLDER = OUTPUT_FOLDER / "tables"
REFERENCE_CSV = S20.TABLES_FOLDER / "baseline_severity_comparison_masks.csv"   # audit, read only

N_COLORS = 6                  # dominant colors per figure
KMEANS_SAMPLE = 120_000       # pixels used to FIT the clusters (all of them are then assigned)
KMEANS_SEED = 20261014
MIN_DAMAGED = 60              # fewer damaged pixels: no clusters (the figure says so)
QUADRANTS = S20.QUADRANTS
# Common FIXED axis: the class colors of script 20 (yellow of chlorosis, brown of necrosis)
AXIS_YELLOW_RGB = S20.CLASS_COLOR["chlorosis"]
AXIS_BROWN_RGB = S20.CLASS_COLOR["necrosis"]
AXIS_YELLOW_LAB = S20.rgb_to_lab(np.array(AXIS_YELLOW_RGB, np.uint8).reshape(1, 1, 3)).reshape(3)
AXIS_BROWN_LAB = S20.rgb_to_lab(np.array(AXIS_BROWN_RGB, np.uint8).reshape(1, 1, 3)).reshape(3)
AXIS_HEX = ("#{:02X}{:02X}{:02X}".format(*AXIS_YELLOW_RGB), "#{:02X}{:02X}{:02X}".format(*AXIS_BROWN_RGB))

def _hue_deg(lab):
    """CIELAB hue angle h_ab in degrees [0, 360) (0 = red/magenta, 90 = yellow, 180 = green)."""
    lab = np.asarray(lab, np.float64)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360


# The position is measured by HUE (angle h_ab), not by projection: it does not depend on how
# dark the pixel is. The ends are the hues of the two fixed axis colors above.
AXIS_H_YELLOW = 105.0   # deg (t = 0); raised from the class yellow (~93.6 deg) so olive-yellow is on-axis
AXIS_H_BROWN = float(_hue_deg(AXIS_BROWN_LAB))        # ~56.6 deg (t = 1)
HUE_MARGIN = 25.0       # deg tolerated beyond each end (olive-yellow side / red-orange side)
OFFSCOPE_H_BLUE = 160.0   # deg: hue above this = blue (tarp); off-scope for EVERY class
CHROMA_MIN = 5.0      # below this C*ab the hue is unstable (gray, shadow): off-axis
OFF_AXIS_COLOR = (0.33, 0.45, 0.62)                   # pixels without a valid position
INK, INK_SECONDARY, GRID = S20.INK, S20.INK_SECONDARY, S20.GRID
BACKGROUND_COLOR = (0.10, 0.10, 0.10)
HEALTHY_COLOR = (0.30, 0.33, 0.30)      # dark enough for the painted damaged pixels to stand out

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": INK_SECONDARY,
                     "axes.labelcolor": INK, "xtick.color": INK_SECONDARY,
                     "ytick.color": INK_SECONDARY, "figure.facecolor": "white"})


def verify(condition, message):
    if not condition:
        raise S20.AuditError(message)


# --------------------------------------------------------------------------
# SPECTRUM: yellow -> brown axis in CIELAB
# --------------------------------------------------------------------------
def spectrum_lut(c_yellow, c_brown, n=256):
    """(n, 3) float RGB [0,1]: linear interpolation in CIELAB between the two ends."""
    w = np.linspace(0, 1, n, dtype=np.float32)[:, None]
    lab = (1 - w) * np.asarray(c_yellow, np.float32) + w * np.asarray(c_brown, np.float32)
    return np.clip(cv2.cvtColor(lab.reshape(1, n, 3), cv2.COLOR_Lab2RGB), 0, 1)[0]


def hue_position(lab_px, mask_off=True):
    """
    Position t of each pixel on the yellow -> brown axis, measured by HUE:
        t = (h_yellow - h) / (h_yellow - h_brown), clipped to [0, 1]
    (t = 0 at the hue of the fixed yellow, t = 1 at the hue of the fixed brown/orange). Only
    the angle counts: a dark brown and a bright orange of the same hue have the same t.
    Pixels with no meaningful hue on this axis get t = NaN ("off-axis"): chroma C*ab below
    CHROMA_MIN (gray, deep shadow) or hue more than HUE_MARGIN degrees beyond an end (greens
    on one side, reds on the other, and the blues of the tarp).
    """
    lab_px = np.asarray(lab_px, np.float64)
    h = _hue_deg(lab_px)
    chroma = np.hypot(lab_px[..., 1], lab_px[..., 2])
    t = np.clip((AXIS_H_YELLOW - h) / (AXIS_H_YELLOW - AXIS_H_BROWN), 0, 1)
    off = ((chroma < CHROMA_MIN) | (h > AXIS_H_YELLOW + HUE_MARGIN)
           | (h < AXIS_H_BROWN - HUE_MARGIN))
    if mask_off:
        t[off] = np.nan
    return t.astype(np.float32)


# --------------------------------------------------------------------------
# DOMINANT COLORS: k-means in CIELAB
# --------------------------------------------------------------------------
def dominant_colors(lab_px, is_necrosis, c_yellow, c_brown, seed_key):
    """
    List of dicts, one per cluster, ordered along the yellow -> brown axis:
    Hex, RGB, LAB, role (majority class of its pixels), pixel count. Fitted on
    a uniform sample (KMEANS_SAMPLE) and every damaged pixel is then assigned
    to its nearest center, so the percentages are exact, not estimated.
    """
    n = len(lab_px)
    if n < MIN_DAMAGED:
        return []
    k = int(min(N_COLORS, max(1, n // 200)))
    rng = np.random.default_rng(KMEANS_SEED + zlib.crc32(seed_key.encode()))
    sample = lab_px if n <= KMEANS_SAMPLE else lab_px[rng.choice(n, KMEANS_SAMPLE, replace=False)]
    cv2.setRNGSeed(KMEANS_SEED + zlib.crc32(seed_key.encode()) % 1_000_003)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.1)
    _, _, centers = cv2.kmeans(np.ascontiguousarray(sample, np.float32), k, None, crit, 3,
                               cv2.KMEANS_PP_CENTERS)
    label = np.empty(n, np.int32)
    for i in range(0, n, 200_000):                 # all the pixels, in blocks
        d = np.linalg.norm(lab_px[i:i + 200_000, None, :] - centers[None, :, :], axis=2)
        label[i:i + 200_000] = np.argmin(d, axis=1)
    out = []
    for j in range(k):
        sel = label == j
        cnt = int(sel.sum())
        if cnt == 0:
            continue
        lab_c = centers[j].astype(np.float32)
        rgb = S20.lab_to_rgb8(lab_c)
        out.append(OrderedDict([
            ("Hex", S20.hex_from_lab(lab_c)), ("R", int(rgb[0])), ("G", int(rgb[1])),
            ("B", int(rgb[2])), ("L", round(float(lab_c[0]), 3)), ("a", round(float(lab_c[1]), 3)),
            ("b", round(float(lab_c[2]), 3)),
            ("Hue_deg", round(float(_hue_deg(lab_c)), 1)),
            ("Role", "necrosis" if is_necrosis[sel].mean() > 0.5 else "chlorosis"),
            ("Pixels", cnt),
            ("t", float(hue_position(lab_c[None, :], mask_off=False)[0]))]))
    out.sort(key=lambda r: r["t"])
    for rank, r in enumerate(out, 1):
        r["Order_Yellow_to_Brown"] = rank
    return out


# --------------------------------------------------------------------------
# FIGURE
# --------------------------------------------------------------------------
BL_NOTE = {"text": ""}      # set per capture in main(): centroids of the plant (M1)


def axes_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.5)


def palette_figure(capture, mission, group, scope_label, rgb_shape, scope, healthy_px,
                   dam_px, t_map, t_vals, clusters, n_total, counts, lut, ends, path, excl=None):
    """
    scope: boolean matrix (full frame) of the evaluated pixels of the scope.
    healthy_px / dam_px: boolean matrices (full frame) already restricted to the scope.
    t_map: float matrix (full frame) with t for the damaged pixels (nan elsewhere).
    counts: (n_healthy, n_chlorosis, n_necrosis) of the BIOLOGICAL damage (on-axis only);
    n_total = fixed rarefied total of the scope (denominator). excl: (n_excluded, n_dam_s20, n_total_s20, sev_s20).
    ends: (hex_yellow, hex_brown).
    """
    ys, xs = np.nonzero(scope)
    y0, y1 = max(0, ys.min() - 40), min(scope.shape[0], ys.max() + 41)
    x0, x1 = max(0, xs.min() - 40), min(scope.shape[1], xs.max() + 41)
    sub = (slice(y0, y1), slice(x0, x1))

    canvas = np.empty(((y1 - y0), (x1 - x0), 3), np.float32)
    canvas[:] = BACKGROUND_COLOR
    canvas[healthy_px[sub]] = HEALTHY_COLOR
    dm = dam_px[sub]
    if dm.any():
        tv = t_map[sub][dm]
        canvas[dm] = lut[np.clip((tv * 255).round().astype(int), 0, 255)]

    n_h, n_c, n_n = counts
    n_dam = n_c + n_n
    n_eval = n_h + n_dam                     # evaluated = healthy + real biological damage
    n_excl_tot = n_total - n_eval            # off-scope: tarp / shadow / gray / off-axis
    sev = 100 * n_dam / max(n_eval, 1)

    fig = plt.figure(figsize=(14.5, 7.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1], height_ratios=[1, 1.05],
                  hspace=0.42, wspace=0.16, left=0.03, right=0.985, top=0.84, bottom=0.115)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.imshow(canvas, interpolation="nearest")
    ax_img.axis("off")
    ax_img.set_title("Biological damage painted by hue position (off-axis px excluded)",
                     fontsize=10.5, color=INK, pad=8)

    # ---- spectrum: density above the bar --------------------------------------
    sp = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[3.2, 1], hspace=0.04)
    ax_d = fig.add_subplot(sp[0])
    ax_b = fig.add_subplot(sp[1], sharex=ax_d)
    ax_b.imshow(lut[None, :, :], aspect="auto", extent=[0, 100, 0, 1], interpolation="bilinear")
    ax_b.set_yticks([])
    ax_b.set_xticks([0, 25, 50, 75, 100])
    hue_at = lambda p: AXIS_H_YELLOW - p / 100 * (AXIS_H_YELLOW - AXIS_H_BROWN)
    ax_b.set_xticklabels(
        [f"0 %\nh = {hue_at(0):.0f}°\nyellow end"] +
        [f"{p} %\nh = {hue_at(p):.0f}°" for p in (25, 50, 75)] +
        [f"100 %\nh = {hue_at(100):.0f}°\nbrown end"], fontsize=8.5)
    ax_b.get_xticklabels()[0].set_ha("left")        # the end labels stay inside the figure
    ax_b.get_xticklabels()[-1].set_ha("right")
    ax_b.set_xlabel(f"position by hue (h, CIELAB):  YELLOW {ends[0]}  ->  BROWN {ends[1]}",
                    fontsize=8.8, color=INK)
    for s in ("top", "right", "left"):
        ax_b.spines[s].set_visible(False)
    plt.setp(ax_d.get_xticklabels(), visible=False)
    axes_style(ax_d)
    ax_d.set_ylabel("share of damaged px (%)", fontsize=9)
    t_ok = t_vals
    if len(t_ok):
        hist, edges = np.histogram(t_ok * 100, bins=50, range=(0, 100))
        share = 100 * hist / len(t_vals)
        ax_d.fill_between((edges[:-1] + edges[1:]) / 2, share, step=None, color="#3b3b3b",
                          alpha=0.85, linewidth=0)
        q1, med, q3 = (float(np.percentile(t_ok, p)) * 100 for p in (25, 50, 75))
        ax_d.axvspan(q1, q3, color="#2a78d6", alpha=0.16, linewidth=0)
        ax_d.axvline(med, color="#2a78d6", linewidth=1.8)
        ax_d.text(med, ax_d.get_ylim()[1] * 0.97, f" median {med:.1f} %\n IQR {q1:.1f}-{q3:.1f} %",
                  color="#1c5cab", fontsize=8.5, va="top", ha="left" if med < 70 else "right")
    else:
        ax_d.text(0.5, 0.5, "no biological damage in this scope",
                  transform=ax_d.transAxes, ha="center", va="center", fontsize=10,
                  color=INK_SECONDARY)
    if excl is not None:
        ax_d.text(0.995, 0.97, f"excluded (not evaluable): {n_excl_tot:,} px\n"
                               f"off-axis: C* < {CHROMA_MIN:.0f} or hue beyond ±{HUE_MARGIN:.0f}°",
                  transform=ax_d.transAxes, ha="right", va="top", fontsize=7.8,
                  color=INK_SECONDARY)
    ax_d.set_xlim(0, 100)
    ax_d.set_title("Hue position of the biological damage on the yellow -> brown spectrum",
                   fontsize=10.5, color=INK, pad=8)

    # ---- dominant colors ------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    axes_style(ax_c)
    ax_c.set_title(f"Dominant colors of the damaged pixels (K = {N_COLORS}, CIELAB)",
                   fontsize=10.5, color=INK, pad=8)
    if clusters:
        pct = [100 * c["Pixels"] / n_dam for c in clusters]
        x = np.arange(len(clusters))
        ax_c.bar(x, pct, color=[c["Hex"] for c in clusters], edgecolor=INK, linewidth=0.7,
                 width=0.72)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels([f"{c['Hex']}\n{c['Role']}\nh={c['Hue_deg']:.0f}°"
                              for c in clusters], fontsize=7.6)
        top = max(pct) * 1.18
        ax_c.set_ylim(0, top)
        for xi, p in zip(x, pct):
            ax_c.text(xi, p + top * 0.012, f"{p:.1f} %", ha="center", va="bottom", fontsize=8.5,
                      color=INK)
        ax_c.set_ylabel("% of the damaged pixels", fontsize=9)
        ax_c.set_xlabel("bar color = exact cluster color; ordered by hue, yellow -> brown", fontsize=8.3,
                        color=INK_SECONDARY)
        ax_c.grid(axis="y", color=GRID, linewidth=0.8)
        ax_c.set_axisbelow(True)
    else:
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        ax_c.text(0.5, 0.5, f"fewer than {MIN_DAMAGED} damaged pixels:\nclusters not computed",
                  transform=ax_c.transAxes, ha="center", va="center", fontsize=10,
                  color=INK_SECONDARY)

    fig.suptitle(f"{capture} ({mission}, group {group}) -- {scope_label}\n"
                 f"total {n_total:,} px  =  evaluated {n_eval:,} (healthy {n_h:,} + biological damage "
                 f"{n_dam:,})  +  excluded {n_excl_tot:,} (tarp / shadow / off-axis)\n"
                 f"real biological severity = {n_dam:,} / {n_eval:,} = {sev:.2f} %"
                 + (f"   (script 20: {excl[3]:.2f} %)" if excl else "")
                 + f"   |   chlorosis {n_c:,}  necrosis {n_n:,}",
                 fontsize=10.8, color=INK, y=0.99)
    if BL_NOTE["text"]:
        fig.text(0.5, 0.012, BL_NOTE["text"], ha="center", va="bottom", fontsize=7.4,
                 color=INK_SECONDARY)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# ANALYSIS OF ONE SCOPE (whole leaf or one quadrant)
# --------------------------------------------------------------------------
def analyze_scope(capture, mission, visit, mid, group, scope_name, scope_label, scope, classes,
                  rgb_ms, lab_full, t_full, lut, c_yellow, c_brown, ends, ref_row, path):
    healthy_px = classes["healthy"] & scope
    dam20_px = (classes["chlorosis"] | classes["necrosis"]) & scope     # damage per script 20
    n_h20 = int(healthy_px.sum())
    n_c20 = int((classes["chlorosis"] & scope).sum())
    n_n20 = int((classes["necrosis"] & scope).sum())
    n_total20 = int(scope.sum())
    verify(n_h20 + n_c20 + n_n20 == n_total20, f"{capture} {scope_name}: the classes do not cover the scope")
    sev20 = 100 * (n_c20 + n_n20) / max(n_total20, 1)

    # STRICT chromatic filter BEFORE assigning biological categories: blue (h > 160 deg) or
    # gray/shadow (C*ab < CHROMA_MIN) pixels are "background / not evaluable": neither healthy
    # nor damaged, whatever script 20 called them.
    lab_h = lab_full[healthy_px]
    off_h = (np.hypot(lab_h[:, 1], lab_h[:, 2]) < CHROMA_MIN) | (_hue_deg(lab_h) > OFFSCOPE_H_BLUE)
    n_excl_h = int(off_h.sum())
    healthy_px = healthy_px.copy()
    healthy_px[healthy_px] = ~off_h                                      # evaluated healthy
    n_h = n_h20 - n_excl_h
    dam_px = dam20_px & np.isfinite(t_full)                              # biological damage
    n_c = int((classes["chlorosis"] & dam_px).sum())
    n_n = int((classes["necrosis"] & dam_px).sum())
    n_excl = (n_c20 + n_n20) - (n_c + n_n)                               # excluded from the damage
    n_total = n_total20                                                  # fixed rarefied N of the scope
    verify(n_h + n_c + n_n + n_excl + n_excl_h == n_total,
           f"{capture} {scope_name}: evaluated + excluded do not add up to the rarefied total")
    excl = (n_excl + n_excl_h, n_c20 + n_n20, n_total20, sev20)

    lab_d = lab_full[dam_px]
    t_vals = t_full[dam_px]
    clusters = dominant_colors(lab_d, classes["necrosis"][dam_px], c_yellow, c_brown,
                               f"{capture}_{scope_name}")
    if clusters:
        verify(sum(c["Pixels"] for c in clusters) == n_c + n_n,
               f"{capture} {scope_name}: the clusters do not add up to the damaged pixels")

    palette_figure(capture, mission, group, scope_label, scope.shape, scope, healthy_px, dam_px,
                   t_full, t_vals, clusters, n_total, (n_h, n_c, n_n), lut, ends, path, excl)

    meta = OrderedDict([("Capture", capture), ("Mask", mid), ("Group", group),
                        ("Mission", mission), ("Visit", visit), ("Scope", scope_name)])
    colors = []
    for c in clusters:
        colors.append(OrderedDict(list(meta.items()) + [
            ("Order_Yellow_to_Brown", c["Order_Yellow_to_Brown"]), ("Hex", c["Hex"]),
            ("R", c["R"]), ("G", c["G"]), ("B", c["B"]), ("L", c["L"]), ("a", c["a"]),
            ("b", c["b"]), ("Hue_deg", c["Hue_deg"]), ("Role", c["Role"]), ("Pixels", c["Pixels"]),
            ("Pct_of_Damaged", round(100 * c["Pixels"] / (n_c + n_n), 2)),
            ("Pct_of_Scope", round(100 * c["Pixels"] / n_total, 2)),
            ("Position_on_Axis_pct", round(100 * c["t"], 2))]))
    t_ok = t_vals
    n_off = n_excl
    spectrum = OrderedDict(list(meta.items()) + [
        ("Scope_Pixels", n_total), ("Evaluated_Pixels", n_h + n_c + n_n),
        ("Excluded_Pixels", n_excl + n_excl_h), ("Excluded_Healthy_Pixels", n_excl_h),
        ("Excluded_Damaged_Pixels", n_excl),
        ("Healthy_Pixels", n_h), ("Chlorosis_Pixels", n_c),
        ("Necrosis_Pixels", n_n), ("Damaged_Pixels", n_c + n_n),
        ("Severity_pct", round(100 * (n_c + n_n) / max(n_h + n_c + n_n, 1), 2)),
        ("Severity_Script20_pct", round(sev20, 2)),
        ("Damaged_Pixels_Script20", n_c20 + n_n20),
        ("Off_Axis_Pixels", n_off),
        ("Off_Axis_pct_of_Damaged", round(100 * n_off / max(n_c20 + n_n20, 1), 2))])
    for name, p in (("Mean", None), ("P10", 10), ("P25", 25), ("Median", 50), ("P75", 75),
                    ("P90", 90)):
        if len(t_ok):
            v = float(t_ok.mean()) if p is None else float(np.percentile(t_ok, p))
            spectrum[f"Position_{name}_pct"] = round(100 * v, 2)
        else:
            spectrum[f"Position_{name}_pct"] = np.nan
    spectrum.update(ref_row)
    return colors, spectrum


# --------------------------------------------------------------------------
# REPORT OF THE COLOR THRESHOLDS
# --------------------------------------------------------------------------
def threshold_report(bl_rows):
    """
    Prints and returns (DataFrame) the exact CIELAB coordinates and hue angles that delimit
    healthy (green) / chlorosis (olive-yellow) / necrosis (brown) for each plant, plus the
    constants of the yellow -> brown hue axis. The classification of script 20 is NEAREST
    CENTROID (Delta E 1976) to the three centroids of the plant (M1): there is no single
    fixed hue cut. The boundary between two classes is the plane equidistant from their two
    centroids; its midpoint is reported ("boundary" rows).
    """
    rows = []
    for mid, bl in bl_rows.items():
        cent = {}
        for role in S20.ROLES:
            pre = S20.ROLE_SHORT[role]
            c = np.array([bl[f"{pre}_L"], bl[f"{pre}_a"], bl[f"{pre}_b"]], np.float64)
            cent[role] = c
            rows.append(OrderedDict([
                ("Mask", mid), ("Group", S20.group_of(mid)), ("Item", f"centroid {role}"),
                ("Hex", bl[f"{pre}_Hex"]), ("L", c[0]), ("a", c[1]), ("b", c[2]),
                ("Hue_deg", bl[f"{pre}_h_ab_degrees"]), ("Chroma", bl[f"{pre}_Chroma"]),
                ("DeltaE76_between_centroids", np.nan), ("Source", bl[f"{pre}_Source"])]))
        for a, b in (("healthy", "chlorosis"), ("chlorosis", "necrosis")):
            m = (cent[a] + cent[b]) / 2
            rows.append(OrderedDict([
                ("Mask", mid), ("Group", S20.group_of(mid)), ("Item", f"boundary {a} | {b}"),
                ("Hex", S20.hex_from_lab(m.astype(np.float32))), ("L", m[0]), ("a", m[1]),
                ("b", m[2]), ("Hue_deg", float(_hue_deg(m))), ("Chroma", float(np.hypot(m[1], m[2]))),
                ("DeltaE76_between_centroids", float(np.linalg.norm(cent[a] - cent[b]))),
                ("Source", "midpoint of the two centroids (equidistant plane)")]))
    df = pd.DataFrame(rows).round(2)

    print("\n=== COLOR THRESHOLDS (CIELAB; h_ab: ~90 yellow, ~105 olive, 130-160 green, ~57 brown) ===")
    print("  Classification (script 20): nearest centroid, Delta E 1976, centroids of the plant's M1.")
    print(f"  Yellow -> brown hue axis:  t=0 at h={AXIS_H_YELLOW:.1f} deg, t=1 at h={AXIS_H_BROWN:.1f} deg "
          f"(class ends {AXIS_HEX[0]} / {AXIS_HEX[1]})")
    print(f"  Excluded from the damage (off-axis): C*ab < {CHROMA_MIN:.0f}, or h > "
          f"{AXIS_H_YELLOW + HUE_MARGIN:.0f} deg, or h < {AXIS_H_BROWN - HUE_MARGIN:.1f} deg")
    for mid in bl_rows:
        print(f"  {mid} ({S20.group_of(mid)}):")
        for _, r in df[df.Mask == mid].iterrows():
            print(f"    {r['Item']:<26} {r['Hex']}  L={r['L']:6.2f} a={r['a']:7.2f} b={r['b']:7.2f}  "
                  f"h={r['Hue_deg']:6.1f} deg  C*={r['Chroma']:5.1f}"
                  + ("" if np.isnan(r['DeltaE76_between_centroids'])
                     else f"  (dE between centroids {r['DeltaE76_between_centroids']:.1f})"))
    return df


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="Chromatic range analysis (spectrum + dominant colors) per plant, "
                    "global and per quadrant, on the baseline of script 20.")
    ap.add_argument("--layer", default=S20.DEFAULT_LAYER,
                    help=f".npz layer that defines the mask (default {S20.DEFAULT_LAYER})")
    ap.add_argument("--n-pixels", type=int, default=None,
                    help="pixels per mask after rarefaction (default: the smallest of each group)")
    args = ap.parse_args()
    if args.layer != "prod_sam2":
        sys.exit("script 23 evaluates ONLY the SAM2 masks (prod_sam2); --layer cannot change it")

    if not REFERENCE_CSV.exists():
        sys.exit(f"{REFERENCE_CSV} does not exist: run script 20 first "
                 "(its table is used to audit this script)")
    ref = pd.read_csv(REFERENCE_CSV, encoding="utf-8-sig").set_index("Capture")

    captures = S20.list_captures()
    if not captures:
        sys.exit(f"No captures with RGB photo + .npz ({paths.DATA}, {S20.NPZ_FOLDER})")
    visits = sorted({v for _, v, *_ in captures})
    missions = OrderedDict((f"M{i}", v) for i, v in enumerate(visits, 1))
    mission_of = {v: m for m, v in missions.items()}
    print(f"  {len(captures)} captures | missions: " + ", ".join(f"{m}={v}" for m, v in missions.items()))

    # ---- PREPARATION: exactly the flow of script 20 ---------------------------
    print("\n=== PREPARATION of the masks (same as script 20) ===")
    prepared, by_mask, capture_group = OrderedDict(), OrderedDict(), {}
    captures = sorted(captures, key=lambda t: (S20.taxonomic_key(S20.mask_id(t[0])), t[1]))
    for plant, visit, jpg, g, npz in captures:
        mid = S20.mask_id(plant)
        capture = f"{mid}_{visit}"
        print(f"  -- {capture} ({mission_of[visit]}, group {S20.group_of(mid)})")
        try:
            prepared[capture] = S20.prepare_capture(jpg, g, npz, args.layer)
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"    [ERROR] {e}; capture skipped")
            continue
        capture_group[capture] = S20.group_of(mid)
        by_mask.setdefault(mid, []).append((visit, jpg))
    if not prepared:
        sys.exit("No capture could be prepared")
    full = {t: int(p[1].sum()) for t, p in prepared.items()}
    print("\n=== SCALING: uniform rarefaction, N per biological group ===")
    n_group = S20.target_n_per_group(full, capture_group, args.n_pixels)
    for capture, (rgb, msk, inl, outside) in prepared.items():
        prepared[capture] = (rgb, S20.rarefy(msk, n_group[capture_group[capture]], capture), inl,
                             outside, full[capture])

    print("\n  Check: layer prod_sam2 on all the captures, same exact N inside each group")
    for group, n in n_group.items():
        members = [t for t in prepared if capture_group[t] == group]
        sizes = {t: int(prepared[t][1].sum()) for t in members}
        verify(all(v == n for v in sizes.values()),
               f"group {group}: not every capture has exactly {n:,} px: {sizes}")
        missions_g = sorted({t[len('mask_XX_'):] for t in members})
        print(f"    {group}: {len(members)} captures x {n:,} px exactly | visits: {', '.join(missions_g)}")

    # ---- BASELINES (M1 of each mask) -------------------------------------------
    baselines, bl_rows = {}, {}
    for mid in sorted(by_mask, key=S20.taxonomic_key):
        capture_m1 = f"{mid}_{missions['M1']}"
        if capture_m1 not in prepared:
            print(f"  [WARNING] {mid} has no valid Mission 1 capture: its captures are skipped")
            continue
        rgb_m1, msk_m1 = prepared[capture_m1][:2]
        centroids, bl_row = S20.extract_plant_baseline(mid, rgb_m1, msk_m1)
        baselines[mid], bl_rows[mid] = centroids, bl_row
        print(f"  {mid}: baseline (classification only)  Green {bl_row['Green_Hex']} | "
              f"Yellow {bl_row['Yellow_Hex']} | Brown {bl_row['Brown_Hex']}")

    thr = threshold_report(bl_rows)
    TABLES_FOLDER.mkdir(parents=True, exist_ok=True)
    thr.to_csv(TABLES_FOLDER / "color_thresholds.csv", index=False, encoding="utf-8-sig")

    # ---- ANALYSIS -----------------------------------------------------------------
    print("\n=== CHROMATIC ANALYSIS (global + Q1-Q4) ===")
    colors_global, colors_quartering = {}, {}
    spectrum_rows = {}
    n_fig = 0
    for capture, (rgb_ms, mask, inliers, outside, n_full) in prepared.items():
        visit = capture[len("mask_XX_"):]
        mid = capture[:len("mask_XX")]
        if mid not in baselines:
            continue
        group, mission = capture_group[capture], mission_of[visit]
        centroids, bl_row = baselines[mid], bl_rows[mid]
        BL_NOTE["text"] = ("plant M1 centroids (nearest-centroid class, Delta E 1976):  "
                           + "   ".join(f"{S20.ROLE_SHORT[r]} {bl_row[S20.ROLE_SHORT[r] + '_Hex']} "
                                        f"h={bl_row[S20.ROLE_SHORT[r] + '_h_ab_degrees']:.0f}°"
                                        for r in S20.ROLES)
                           + f"   |   off-axis excluded: C*<{CHROMA_MIN:.0f} or h outside "
                             f"{AXIS_H_BROWN - HUE_MARGIN:.0f}-{AXIS_H_YELLOW + HUE_MARGIN:.0f}°")
        c_yellow, c_brown = AXIS_YELLOW_LAB, AXIS_BROWN_LAB     # common fixed axis (same for every plant)
        ends = AXIS_HEX
        ref_row = OrderedDict([("Axis", "common_fixed_by_hue"), ("Yellow_End_Hex", ends[0]),
                               ("Brown_End_Hex", ends[1]),
                               ("Yellow_End_Hue_deg", round(AXIS_H_YELLOW, 2)),
                               ("Brown_End_Hue_deg", round(AXIS_H_BROWN, 2)),
                               ("Chroma_Min", CHROMA_MIN), ("Hue_Margin_deg", HUE_MARGIN)])
        lut = spectrum_lut(c_yellow, c_brown)

        classes, _, _ = S20.classify(rgb_ms, mask, centroids)
        damaged = classes["chlorosis"] | classes["necrosis"]
        total, n_dam = int(mask.sum()), int((damaged & mask).sum())

        # ---- AUDIT against script 20 (global) ---------------------------------
        verify(capture in ref.index, f"{capture} is not in {REFERENCE_CSV.name}")
        verify((total, n_dam) == (int(ref.loc[capture, "L1_Total_Pixels"]),
                                  int(ref.loc[capture, "L1_Damaged_Pixels"])),
               f"{capture}: global severity differs from script 20 "
               f"({n_dam:,}/{total:,} vs {int(ref.loc[capture, 'L1_Damaged_Pixels']):,}/"
               f"{int(ref.loc[capture, 'L1_Total_Pixels']):,})")

        lab_full = S20.rgb_to_lab(rgb_ms)
        t_full = np.full(mask.shape, np.nan, np.float32)
        dam_all = damaged & mask
        t_full[dam_all] = hue_position(lab_full[dam_all])     # NaN = off the hue axis

        cx, cy, quad, _ = S20.quartering(mask, dam_all)
        left = np.arange(mask.shape[1])[None, :] < cx      # same rule as quartering(): x < cx
        top = np.arange(mask.shape[0])[:, None] < cy       #                            y < cy
        scopes = OrderedDict([("Q1", top & left), ("Q2", top & ~left),
                              ("Q3", ~top & left), ("Q4", ~top & ~left)])
        # ---- AUDIT against script 20 (quadrants) -------------------------------
        for q, region in scopes.items():
            got = (int((mask & region).sum()), int((dam_all & region).sum()))
            verify(got == quad[q][:2] == (int(ref.loc[capture, f"{q}_Total_Pixels"]),
                                          int(ref.loc[capture, f"{q}_Damaged_Pixels"])),
                   f"{capture} {q}: counts differ from script 20")

        path_g = GLOBAL_FOLDER / group / mid / f"{capture}_palette_global.png"
        col, spec = analyze_scope(capture, mission, visit, mid, group, "global",
                                  "whole leaf (global severity)", mask, classes, rgb_ms,
                                  lab_full, t_full, lut, c_yellow, c_brown, ends, ref_row, path_g)
        colors_global.setdefault(group, []).extend(col)
        spectrum_rows.setdefault(group, []).append(spec)
        n_fig += 1
        for q, region in scopes.items():
            label = f"quadrant {q} ({S20.QUADRANT_NAME[q]})"
            path_q = QUARTERING_FOLDER / group / mid / f"{capture}_{q}_palette.png"
            col, spec = analyze_scope(capture, mission, visit, mid, group, q, label, mask & region,
                                      classes, rgb_ms, lab_full, t_full, lut, c_yellow, c_brown,
                                      ends, ref_row, path_q)
            colors_quartering.setdefault(group, []).extend(col)
            spectrum_rows[group].append(spec)
            n_fig += 1
        print(f"  {capture} ({mission}): audit OK vs script 20 | 5 figures")

    # ---- TABLES ----------------------------------------------------------------------
    for group in spectrum_rows:
        folder = TABLES_FOLDER / group
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(colors_global.get(group, [])).to_csv(
            folder / "dominant_colors_global.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(colors_quartering.get(group, [])).to_csv(
            folder / "dominant_colors_quartering.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(spectrum_rows[group]).to_csv(
            folder / "spectrum_position.csv", index=False, encoding="utf-8-sig")

    print(f"\nDONE: {n_fig} figures in {OUTPUT_FOLDER}")
    print("  The outputs of scripts 19-22 were not touched.")


if __name__ == "__main__":
    main()
