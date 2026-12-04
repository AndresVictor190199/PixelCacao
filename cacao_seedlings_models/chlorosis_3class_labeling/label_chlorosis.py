"""
Automatic 3-class leaf labelling + colour metrics.

    0 background
    1 green     healthy leaf                        H 35-95   (chlorophyll present)
    2 brown     necrosis / dry leaf                 H  5-22
    3 yellow    chlorosis / early senescence        H 22-35

OpenCV HSV ranges (H 0-179, S and V 0-255), the same as in the colour
metrics file:
    blue tarp    H 100-135          -> not foliage
    floor/pot    S < 40 (greyish)   -> not foliage
    soil         V < 55 (very dark) -> not foliage
    foliage      H 5-95, S>=40, V>=55

PLANT CONTOUR (the trained part): instead of the hue-based foliage mask over
the whole frame, the learned contour is used, which is ONLY READ:
  - the 9 manual masks in "plant_dataset"
  - the 23 in "leaf_autolabel_sam_trial" (SAM 2 tuned with the manual ones;
    IoU 0.970 in per-plant cross-validation, versus 0.951 for v3)
So the pot and the tarp are already left out. SAM sometimes leaves loose
pieces of the marker stick and stones: as in the other file, the loose
regions lying entirely in the bottom strip (below 85% of the height) are
removed; the main plant region and the manual contours are not touched.

Inside the contour, pixels that the HSV rule does not accept as foliage
(blue tarp reflection, shadow, grey highlight) are not discarded: they take
the class of the nearest foliage pixel. Exception: bleached dry leaf (pale,
low chroma but warm) -> brown, as in refine_colors.py.

Methods (same ranges, different spatial coherence):
  ranges         each pixel by its hue (direct rule of the other file)
  ranges_kmeans  the same ranges pixel by pixel, but in the doubtful
                 green/yellow band (H 29-41, boundary 35 +- 6) the global
                 K-means palette (k=10, in Lab) of all photos decides: each
                 palette colour is classified with the SAME HSV ranges and the
                 band pixel takes the class of its colour (if its colour is
                 green or yellow; mixed/ambiguous -> the range). Avoids the
                 green/yellow mosaic on olive leaves and on half-yellowed
                 leaves. The yellow/brown boundary (H 22) is always decided
                 pixel by pixel. Default method.
Specks of one class smaller than 400 px touching another class move to the neighbour.

METRICS (per photo, in metrics_summary.csv):
    pct_green        % of the plant that is still green   <- the main metric
    pct_yellow       % chlorotic
    pct_brown        % necrotic / dry
    pct_senescent    % yellow + brown
    foliage_area_pct % of the frame occupied by the plant (captures leaf drop)
    mean_gli         Green Leaf Index (2G-R-B)/(2G+R+B) over the plant
    mean_hue         mean H hue (OpenCV 0-179) of the foliage
  and as controls: pct_*_hsv_direct (pure HSV rule on the foliage, without
  contour or neighbours), pct_undecided, pct_tarp_reflection and
  previous_kmeans_otsu_brown (class 2 of color_refinement_kmeans_otsu).

ILLUMINATION CAVEAT: the 4 visits have very different light. The H hue is the
most robust component (a brightness change moves V, not H), which is why the
main metrics are hue-based proportions. mean_gli does depend on the light
and is reported as support.

NOTE: the original tools/sam_labeler/sam_cacao_labeler.py only knows classes
1 and 2; when opening these masks it turns class 3 into background. Use
sam_cacao_labeler_3class.py (in this folder) to open and save them.

Uses functions from "color_refinement_kmeans_otsu/refine_colors.py" (it only
imports them; it does not modify it).

Usage (from the cacao_seedlings_models folder):
  python chlorosis_3class_labeling/label_chlorosis.py
  python chlorosis_3class_labeling/label_chlorosis.py --method ranges
  python chlorosis_3class_labeling/label_chlorosis.py --edited-palette
"""

import os
import sys
sys.dont_write_bytecode = True      # do not leave __pycache__ in the refine_colors folder
import csv
import json
import time
import argparse
import importlib.util

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RC_DIR = os.path.join(ROOT, "color_refinement_kmeans_otsu")

_spec = importlib.util.spec_from_file_location("refine_colors", os.path.join(RC_DIR, "refine_colors.py"))
RC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RC)

METHODS = ("ranges", "ranges_kmeans")
GREEN, BROWN, YELLOW = 1, 2, 3
CLASS_NAMES = {GREEN: "green", BROWN: "brown", YELLOW: "yellow"}
MIXED, AMBIG = 10, 11
TYPE_NAMES = {GREEN: "green", BROWN: "brown", YELLOW: "yellow", MIXED: "mixed", AMBIG: "ambiguous"}


class C:
    # --- HSV ranges of the metrics file (OpenCV) ---
    S_MIN = 40
    V_MIN = 55
    H_FOLIAGE = (5, 95)
    H_BROWN_MAX = 22         # 5-22 brown
    H_YELLOW_MAX = 35        # 22-35 yellow, 35-95 green
    H_TARP = (100, 135)
    MARKER_TOP = 0.85        # bottom strip of the frame (stone marker)
    # --- coherence with K-means ---
    K_GLOBAL = 10
    MIXED_BAND = 3           # H units: palette colour "mixed" if it is < 3 from 22 or 35
    STRONG = 6               # a pixel contradicts its palette colour if it is >= 6 from the boundary
    GLOBAL_SAMPLE = 20000
    MIN_CLASS_PX = 400
    SEED = 0
    CLASS_RGB = {GREEN: (0, 255, 0), BROWN: (255, 140, 0), YELLOW: (255, 255, 0)}
    BOUNDS = (H_BROWN_MAX, H_YELLOW_MAX)


# ==========================================
# COLOUR
# ==========================================

def range_class(H):
    """Class from the hue ranges (only meaningful inside the foliage)."""
    return np.where(H < C.H_BROWN_MAX, BROWN, np.where(H < C.H_YELLOW_MAX, YELLOW, GREEN)).astype(np.uint8)


def boundary_dist(H):
    return np.min(np.abs(H[..., None].astype(np.float32) - np.array(C.BOUNDS, np.float32)), axis=-1)


def drop_marker(pm):
    """
    Marker stick and stones (always in the bottom strip of the frame): the
    loose regions starting below MARKER_TOP of the height are removed. The
    main plant region is never removed. Only for SAM contours; manual ones
    are not touched.
    """
    n, cc, st, _ = cv2.connectedComponentsWithStats(pm.astype(np.uint8), connectivity=8)
    if n <= 2:
        return pm, 0
    main_id = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    drop = st[:, cv2.CC_STAT_TOP] >= C.MARKER_TOP * pm.shape[0]
    drop[0] = False
    drop[main_id] = False
    if not drop.any():
        return pm, 0
    sel = drop[cc]
    return pm & ~sel, int(sel.sum())


def plant_color(img, pm_full):
    col = RC.plant_color(img, pm_full)          # crop, Lab, pale leaf
    hsv = cv2.cvtColor(col["crop"], cv2.COLOR_RGB2HSV)
    H, S, V = (hsv[..., i].astype(np.int16) for i in range(3))
    pm = col["pm"]
    hue_ok = (H >= C.H_FOLIAGE[0]) & (H <= C.H_FOLIAGE[1])
    col.update(
        H=H, S=S, V=V,
        foliage=pm & hue_ok & (S >= C.S_MIN) & (V >= C.V_MIN),      # HSV rule of the other file
        bright=pm & (V >= C.V_MIN),
        hue_ok=hue_ok,
        tarp=pm & (H >= C.H_TARP[0]) & (H <= C.H_TARP[1]) & (S >= C.S_MIN) & (V >= C.V_MIN),
        pale_dry=col["pale"] & (S < C.S_MIN),                         # bleached dry leaf -> brown
        rcls=range_class(H),
        bdist=boundary_dist(H),
    )
    return col


def centroid_hsv(c):
    rgb = RC.lab_to_rgb(c[0], c[1], c[2] / RC.C.L_WEIGHT)
    return cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0].astype(int)


def cluster_types(centers):
    types = []
    for c in centers:
        h, s, v = centroid_hsv(c)
        if s < C.S_MIN or v < C.V_MIN or not (C.H_FOLIAGE[0] <= h <= C.H_FOLIAGE[1]):
            types.append(AMBIG)
        elif min(abs(h - b) for b in C.BOUNDS) < C.MIXED_BAND:
            types.append(MIXED)
        else:
            types.append(int(range_class(np.array([h]))[0]))
    return np.array(types)


def global_palette(records, edited_path=None):
    if edited_path and os.path.exists(edited_path):
        with open(edited_path) as f:
            pal = json.load(f)
        inv = {v: k for k, v in TYPE_NAMES.items()}
        centers = np.array([p["centroid_a_b_Lweighted"] for p in pal["colors"]], np.float32)
        return centers, np.array([inv[p["class"]] for p in pal["colors"]]), True
    rng = np.random.default_rng(C.SEED)
    xs = []
    for col in records:
        x = RC.features(col, col["bright"])
        xs.append(x[rng.choice(len(x), min(len(x), C.GLOBAL_SAMPLE), replace=False)])
    x = np.concatenate(xs)
    centers = RC.kmeans(x, C.K_GLOBAL, C.SEED, sample=len(x), attempts=6)
    return centers, cluster_types(centers), False


def propagate(pm, known):
    k = known > 0
    if not k.any():
        return np.where(pm, GREEN, 0).astype(np.uint8)
    _, (iy, ix) = distance_transform_edt(~k, return_indices=True)
    out = known[iy, ix]
    out[~pm] = 0
    return out


def finish(pm, known):
    """Undecided -> class of the decided neighbour; specks touching another class -> the neighbour's."""
    lab = propagate(pm, known)
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(2):
        keep = lab.copy()
        changed = False
        for c in CLASS_NAMES:
            n, cc, st, _ = cv2.connectedComponentsWithStats((lab == c).astype(np.uint8), connectivity=8)
            if n <= 1:
                continue
            other = cv2.dilate(((lab > 0) & (lab != c)).astype(np.uint8), k3) > 0
            touches = np.bincount(cc[other & (cc > 0)], minlength=n) > 0
            small = (st[:, cv2.CC_STAT_AREA] < C.MIN_CLASS_PX) & touches
            small[0] = False
            if small.any():
                keep[small[cc]] = 0
                changed = True
        if not changed:
            break
        lab = propagate(pm, keep)
    return lab


def classify(col, method, palette):
    fol, rcls = col["foliage"], col["rcls"]
    known = np.zeros(fol.shape, np.uint8)
    if method == "ranges":
        known[fol] = rcls[fol]
    elif method == "ranges_kmeans":
        centers, types, _ = palette
        bright = col["bright"]
        g = np.full(bright.shape, -1, np.int32)
        g[bright] = RC.assign(RC.features(col, bright), centers)
        t = np.where(g >= 0, types[np.maximum(g, 0)], AMBIG)
        # only the foliage of the HSV rule follows the group; bluish, red, shadow and
        # greyish (S < 40, e.g. beige dry leaf) take the neighbour's class.
        # The palette only decides in the green/yellow band (H 35 +- 6), where the
        # direct rule makes a mosaic on half-yellowed leaves; the yellow/brown
        # boundary (H 22) is decided pixel by pixel.
        known[fol] = rcls[fol]
        band = fol & (np.abs(col["H"] - C.H_YELLOW_MAX) < C.STRONG) & (rcls != BROWN)
        for typ in (GREEN, YELLOW):
            sel = band & (t == typ)
            known[sel] = typ
    else:
        raise ValueError(method)
    known[col["pale_dry"]] = BROWN
    known[~col["pm"]] = 0
    return finish(col["pm"], known)


# ==========================================
# METRICS
# ==========================================

def metrics(col, lab, img_shape):
    pm, fol = col["pm"], col["foliage"]
    n = max(int(pm.sum()), 1)
    nf = max(int(fol.sum()), 1)
    rgb = col["crop"].astype(np.float32)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gli = (2 * G - R - B) / np.maximum(2 * G + R + B, 1.0)
    pct = lambda c: round(100.0 * np.count_nonzero(lab == c) / n, 2)
    direct = col["rcls"][fol]
    return {
        "pct_green": pct(GREEN),
        "pct_yellow": pct(YELLOW),
        "pct_brown": pct(BROWN),
        "pct_senescent": round(pct(YELLOW) + pct(BROWN), 2),
        "foliage_area_pct": round(100.0 * n / (img_shape[0] * img_shape[1]), 3),
        "mean_gli": round(float(gli[pm].mean()), 4),
        "mean_hue": round(float(col["H"][fol].mean()) if fol.any() else float("nan"), 2),
        "pct_green_hsv_direct": round(100.0 * np.count_nonzero(direct == GREEN) / nf, 2),
        "pct_yellow_hsv_direct": round(100.0 * np.count_nonzero(direct == YELLOW) / nf, 2),
        "pct_brown_hsv_direct": round(100.0 * np.count_nonzero(direct == BROWN) / nf, 2),
        "pct_undecided": round(100.0 * (n - nf - np.count_nonzero(col["pale_dry"] & ~fol)) / n, 2),
        "pct_tarp_reflection": round(100.0 * np.count_nonzero(col["tarp"]) / n, 2),
    }


# ==========================================
# FIGURES
# ==========================================

def tint(base, lab, alpha):
    o = base.copy()
    for cls, rgb in C.CLASS_RGB.items():
        sel = lab == cls
        o[sel] = ((1 - alpha) * o[sel] + alpha * np.array(rgb)).astype(np.uint8)
    return o


def method_panel(col, labels, path, width=420):
    crop = col["crop"]
    s = width / float(crop.shape[1])
    size = (width, max(1, int(crop.shape[0] * s)))
    base = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    tiles = [RC.label_tile(base.copy(), "photo")]
    for m in METHODS:
        lab = cv2.resize(labels[m], size, interpolation=cv2.INTER_NEAREST)
        tiles.append(RC.label_tile(tint(base, lab, 0.6), m))
    cv2.imwrite(path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def zoom_panel(col, labels, path, final, size=480):
    """Full-resolution crop where there is the most yellow (or, if none, the most senescence)."""
    target = (labels[final] == YELLOW).astype(np.float32)
    if target.sum() < 2000:
        target = (labels[final] >= BROWN).astype(np.float32)
    target += 0.5 * (labels["ranges"] != labels["ranges_kmeans"])
    sm = cv2.blur(target, (size // 2, size // 2))
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    Hh, Ww = target.shape
    y0 = int(np.clip(cy - size // 2, 0, max(0, Hh - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, Ww - size)))
    base = col["crop"][y0:y0 + size, x0:x0 + size]
    tiles = [RC.label_tile(base.copy(), "photo")]
    for m in METHODS:
        tiles.append(RC.label_tile(tint(base, labels[m][y0:y0 + size, x0:x0 + size], 0.45), m))
    cv2.imwrite(path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


SERIES = {GREEN: ("#2e9e44", "green"), YELLOW: ("#e0b400", "yellow (chlorosis)"), BROWN: ("#8a4b14", "brown (necrosis)")}


def hist_figure(col, centers, types, title, path):
    plt = RC._plt()
    pm = col["pm"] & (col["S"] >= C.S_MIN) & (col["V"] >= C.V_MIN)
    h = col["H"][pm]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (lo, hi), colr, name in (((5, 22), "#8a4b14", "brown 5-22"), ((22, 35), "#e0b400", "yellow 22-35"),
                                 ((35, 95), "#2e9e44", "green 35-95"), (C.H_TARP, "#257de0", "tarp 100-135")):
        ax.axvspan(lo, hi, color=colr, alpha=0.12, lw=0, label=name)
    ax.hist(h, bins=180, range=(0, 180), color="#52514e", edgecolor="none")
    ymax = ax.get_ylim()[1]
    style = {GREEN: ("^", "#2e9e44"), YELLOW: ("o", "#e0b400"), BROWN: ("v", "#8a4b14"),
             MIXED: ("D", "#f47230"), AMBIG: ("x", "#52514e")}
    seen = set()
    for c, ty in zip(centers, types):
        hh = centroid_hsv(c)[0]
        mk, colr = style[int(ty)]
        ax.plot([hh], [ymax * 0.93], marker=mk, ms=9, ls="none", color=colr, markeredgecolor="white",
                label=None if ty in seen else f"K-means colour {TYPE_NAMES[int(ty)]}")
        seen.add(ty)
    ax.set_xlim(0, 180)
    ax.set_xlabel("OpenCV H hue (0-179), plant pixels with S>=40 and V>=55")
    ax.set_ylabel("pixels")
    ax.set_title(title, fontsize=9, color="#0b0b0b")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def palette_figure(centers, types, path, edited):
    plt = RC._plt()
    fig, ax = plt.subplots(figsize=(1.25 * len(centers), 2.3))
    for i, (c, ty) in enumerate(zip(centers, types)):
        rgb = RC.lab_to_rgb(c[0], c[1], c[2] / RC.C.L_WEIGHT) / 255.0
        h, s, v = centroid_hsv(c)
        ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=rgb))
        ax.text(i + 0.46, -0.15, f"{i}: {TYPE_NAMES[int(ty)]}\nH {h}  S {s}  V {v}",
                ha="center", va="top", fontsize=7.5, color="#0b0b0b")
    ax.set_xlim(-0.1, len(centers))
    ax.set_ylim(-0.75, 1.05)
    ax.axis("off")
    ax.set_title(f"Global K-means palette (k={len(centers)}) classified with the HSV ranges"
                 + (" - edited by hand" if edited else ""), fontsize=9, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def series_figure(rows, path):
    """Plant composition per visit: 100% stacked bars green / yellow / brown, one chart per plant."""
    plt = RC._plt()
    plants = sorted({r["plant"] for r in rows})
    visits = sorted({r["visit"] for r in rows})
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.4), sharey=True)
    for ax, plant in zip(axs.ravel(), plants):
        for i, v in enumerate(visits):
            r = [x for x in rows if x["plant"] == plant and x["visit"] == v]
            if not r:
                continue
            bottom = 0.0
            for cls in (GREEN, YELLOW, BROWN):
                val = r[0][f"pct_{CLASS_NAMES[cls]}"]
                ax.bar(i, val, bottom=bottom, width=0.62, color=SERIES[cls][0], edgecolor="white",
                       linewidth=2, label=SERIES[cls][1] if (plant == plants[0] and i == 0) else None)
                bottom += val
            ax.text(i, 101.5, f"{r[0]['pct_green']:.0f}", ha="center", va="bottom", fontsize=8, color="#52514e")
        ax.set_title(plant, fontsize=10, color="#0b0b0b", pad=14)
        ax.set_xticks(range(len(visits)))
        ax.set_xticklabels([v.replace("visit_2026-", "") for v in visits], fontsize=8, color="#52514e")
        ax.set_ylim(0, 108)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("% of the plant", color="#52514e")
    fig.legend(*axs.ravel()[0].get_legend_handles_labels(), frameon=False, fontsize=9,
               loc="upper right", ncol=3)
    fig.suptitle("Colour composition per visit (number = % green; table: metrics_summary.csv)",
                 fontsize=11, color="#0b0b0b", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ==========================================
# MAIN
# ==========================================

def main():
    ap = argparse.ArgumentParser(description="3 leaf classes (green / yellow / brown) + colour metrics")
    ap.add_argument("--dataset", default=os.path.join(ROOT, "plant_dataset"))
    ap.add_argument("--auto", default=os.path.join(ROOT, "leaf_autolabel_sam_trial"),
                    help="Tuned SAM masks (read only)")
    ap.add_argument("--previous", default=os.path.join(RC_DIR, "outputs", "masks_kmeans_otsu"),
                    help="Previous green/brown masks, only for comparison (read only)")
    ap.add_argument("--output", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--method", default="ranges_kmeans", choices=METHODS)
    ap.add_argument("--edited-palette", dest="edited_palette", action="store_true",
                    help="Use outputs/kmeans_hsv_palette.json edited by hand")
    args = ap.parse_args()
    RC.check_output(args.output, [args.dataset, args.auto, RC_DIR])

    items = RC.collect(args.dataset, args.auto)
    print(f"[*] {len(items)} photos ({sum(i[5] == 'manual' for i in items)} with a manual contour, "
          f"{sum(i[5] == 'sam' for i in items)} with a tuned SAM contour). They are only read.")
    dirs = {k: os.path.join(args.output, k) for k in ("panels", "zoom", "histograms")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    records = []
    for plant, visit, fname, ip, mp, origin in items:
        img, profile = RC.read_image(ip)
        pm = RC.read_mask(mp) > 0
        removed = 0
        if origin == "sam":
            pm, removed = drop_marker(pm)
        col = plant_color(img, pm)
        col["marker_px"] = removed
        records.append((plant, visit, fname, origin, img, profile, pm, col))
    print(f"[*] Colour read in {time.time() - t0:.0f} s")

    pal_path = os.path.join(args.output, "kmeans_hsv_palette.json")
    centers, types, edited = global_palette([r[7] for r in records],
                                            pal_path if args.edited_palette else None)
    if not edited:
        with open(pal_path, "w") as f:
            json.dump({"note": "Change 'class' (green / yellow / brown / mixed / ambiguous) and run "
                               "with --edited-palette",
                       "colors": [{"id": i, "hsv_opencv": [int(v) for v in centroid_hsv(c)],
                                   "rgb": [int(v) for v in RC.lab_to_rgb(c[0], c[1], c[2] / RC.C.L_WEIGHT)],
                                   "class": TYPE_NAMES[int(ty)],
                                   "centroid_a_b_Lweighted": [round(float(v), 3) for v in c]}
                                  for i, (c, ty) in enumerate(zip(centers, types))]}, f, indent=2)
    palette_figure(centers, types, os.path.join(args.output, "kmeans_hsv_palette.png"), edited)
    print("[*] Global K-means palette: " + ", ".join(
        f"H{centroid_hsv(c)[0]}={TYPE_NAMES[int(ty)]}" for c, ty in zip(centers, types)))

    rows = []
    for plant, visit, fname, origin, img, profile, pm, col in records:
        y0, y1, x0, x1 = col["box"]
        labels = {m: classify(col, m, (centers, types, edited)) for m in METHODS}
        row = {"plant": plant, "visit": visit, "file": fname, "contour": origin, "method": args.method}
        row.update(metrics(col, labels[args.method], img.shape))
        n = max(int(col["pm"].sum()), 1)
        for m in METHODS:
            if m != args.method:
                for cls, name in CLASS_NAMES.items():
                    row[f"pct_{name}_{m}"] = round(100.0 * np.count_nonzero(labels[m] == cls) / n, 2)
        row["marker_px_removed"] = col["marker_px"]
        row["agreement_ranges_vs_ranges_kmeans"] = round(
            100.0 * np.count_nonzero((labels["ranges"] == labels["ranges_kmeans"]) & col["pm"]) / n, 2)
        prev = os.path.join(args.previous, plant, "dataset", "masks", os.path.splitext(fname)[0] + "_mask.tif")
        pmask = RC.read_mask(prev) if os.path.exists(prev) else None
        row["previous_kmeans_otsu_brown"] = (round(100.0 * np.count_nonzero(pmask[y0:y1, x0:x1][col["pm"]] == 2) / n, 2)
                                             if pmask is not None else "")
        rows.append(row)

        stem = f"{plant}_{os.path.splitext(fname)[0]}"
        method_panel(col, labels, os.path.join(dirs["panels"], f"{stem}_methods.jpg"))
        zoom_panel(col, labels, os.path.join(dirs["zoom"], f"{stem}_zoom.jpg"), args.method)
        hist_figure(col, centers, types, f"{plant} {visit}", os.path.join(dirs["histograms"], f"{stem}_hue.png"))

        full = np.zeros(pm.shape, np.uint8)
        full[y0:y1, x0:x1] = labels[args.method]
        root = os.path.join(args.output, "masks_3class", plant, "dataset")
        os.makedirs(os.path.join(root, "masks"), exist_ok=True)
        os.makedirs(os.path.join(root, "overlays"), exist_ok=True)
        base = os.path.splitext(fname)[0]
        RC.save_mask(full, os.path.join(root, "masks", base + "_mask.tif"), profile)
        RC.C.CLASS_RGB = C.CLASS_RGB          # overlay with yellow (in memory only)
        RC.save_overlay(img, full, os.path.join(root, "overlays", base + "_overlay.jpg"))
        print(f"[+] {plant} {visit[6:]} ({origin}): green {row['pct_green']:.1f}% | yellow {row['pct_yellow']:.1f}% "
              f"| brown {row['pct_brown']:.1f}% | area {row['foliage_area_pct']:.2f}% | GLI {row['mean_gli']:.3f} "
              f"| H {row['mean_hue']:.1f} | previous brown {row['previous_kmeans_otsu_brown']}%", flush=True)

    with open(os.path.join(args.output, "metrics_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    series_figure(rows, os.path.join(args.output, "composition_per_visit.png"))
    print(f"\n    mean agreement ranges vs ranges_kmeans: "
          f"{np.mean([r['agreement_ranges_vs_ranges_kmeans'] for r in rows]):.2f}%")
    print(f"[OK] Outputs in {args.output} (masks: masks_3class, method {args.method})")


if __name__ == "__main__":
    main()
