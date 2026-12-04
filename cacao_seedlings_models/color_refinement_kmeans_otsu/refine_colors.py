"""
Refinement of the green (healthy leaf) / brown (damaged leaf) split with
Otsu and K-means.

Takes existing masks as the plant contour (classes 1 and 2 together) and
ONLY READS THEM:
  - the 9 manual ones in "plant_dataset"            (hand-drawn contour)
  - the 23 in "leaf_autolabel_sam_trial"            (tuned SAM 2 contour)
and decides again, inside the plant, what is green and what is brown.
Everything it writes goes to the "outputs" folder next to this file.

Colour: Lab of the smoothed photo; hue h_ab = atan2(b*, a*) (brown/dry
~60-90 degrees, yellow ~95-105, green ~115-140) and chroma C = |(a*, b*)|.

Correction shared by all methods (found while reviewing the fixed rule):
  bluish hues (h < 15 or h > 175 degrees: reflection of the tarp and the sky
  on glossy leaves, and borders mixed with the tarp) are NOT brown. In the
  previous rule (h < 100) they counted as brown: in plant_08 2026-07-20 they
  were 4.8 of the 6.0 points of "brown". Now those pixels, shadows and
  colourless highlights take the class of the nearest reliable pixel.

Compared methods (same colour and same post-processing; only the rule changes):

  fixed        h < 100 degrees -> brown (rule of leaf_autolabel_v3 with the
               bluish-hue correction)
  otsu         Otsu threshold of the h histogram of EACH photo (adapts to the
               light and the state of the plant), limited to 88-108 degrees
  kmeans       GLOBAL K-means palette (k=8) of all photos in (a*, b*, L*/2).
               Each palette colour is green, brown, mixed (centroid within
               < 5 degrees of the global Otsu cut: decided pixel by pixel) or
               ambiguous (centroid without chroma or bluish: neighbour's class).
               Editable in outputs/kmeans_palette.json (--edited-palette).
  kmeans_otsu  the same global K-means palette, but the cut that decides the
               colours (and the mixed groups, pixel by pixel) is the Otsu
               threshold of EACH photo when its hue histogram is bimodal (brown
               peak + green peak); otherwise 100 degrees. Default method.
               (Per-photo K-means was tried: on healthy plants no group comes
               out brown and small spots are lost; it was discarded.)

Otsu is only used if the histogram is bimodal (density at the threshold < 0.85
of the smaller peak); with a single peak (healthy plant) Otsu would split the green.

Bleached dry leaf: pale (high L), low chroma but warm (40-95 degrees)
counts as brown. Specks of one class smaller than 400 px move to the other.

Usage (from the cacao_seedlings_models folder):
  python color_refinement_kmeans_otsu/refine_colors.py
  python color_refinement_kmeans_otsu/refine_colors.py --method otsu
  python color_refinement_kmeans_otsu/refine_colors.py --edited-palette
"""

import os
import csv
import glob
import json
import time
import argparse
import warnings

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

warnings.filterwarnings("ignore")
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass
try:
    import rasterio
except ImportError:
    rasterio = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

METHODS = ("fixed", "otsu", "kmeans", "kmeans_otsu")
GREEN, BROWN, MIXED, AMBIG = 0, 1, 2, 3
TYPE_NAMES = {GREEN: "green", BROWN: "brown", MIXED: "mixed", AMBIG: "ambiguous"}


class C:
    BLUR_SIGMA = 1.5
    L_MIN = 45                  # OpenCV L (0-255); below = shadow
    C_MIN = 8.0                 # minimum chroma to trust the hue of a pixel
    HUE_VALID = (15.0, 175.0)   # outside = bluish (tarp / sky reflection)
    PALE_L = 150                # bleached dry leaf: high L ...
    PALE_C = (3.0, 8.0)         # ... low chroma ...
    PALE_HUE = (40.0, 95.0)     # ... but warm
    FIXED_CUT = 100.0
    OTSU_RANGE = (40.0, 160.0)
    OTSU_CLAMP = (88.0, 108.0)
    VALLEY_MAX = 0.85           # valley / smaller peak: bimodal if below
    K_GLOBAL = 8
    L_WEIGHT = 0.5              # weight of lightness versus colour in K-means
    CLUSTER_C_MIN = 12.0        # group without chroma = ambiguous
    MIXED_BAND = 5.0            # mixed group if its centroid is < 5 degrees from the cut
    SAMPLE = 60000
    GLOBAL_SAMPLE = 20000
    MIN_CLASS_PX = 400
    SEED = 0
    CLASS_RGB = {1: (0, 255, 0), 2: (255, 140, 0)}   # labeler colours


# ==========================================
# I/O (same format as sam_cacao_labeler.py)
# ==========================================

def read_image(path):
    profile, img = None, None
    if rasterio is not None:
        try:
            with rasterio.open(path) as src:
                profile = src.profile
                img = np.dstack((src.read(1), src.read(2), src.read(3)))
        except Exception:
            img, profile = None, None
    if img is None:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        img = None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return img, profile


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    if m.ndim == 3:
        m = m[..., 0]
    return m.astype(np.uint8)


def save_mask(mask, path, profile=None):
    mask = mask.astype(np.uint8)
    if profile and rasterio is not None:
        profile = profile.copy()
        for k in ("photometric", "blockxsize", "blockysize", "tiled"):
            profile.pop(k, None)
        profile.update(driver="GTiff", dtype=rasterio.uint8, count=1, compress="lzw")
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(mask, 1)
    else:
        cv2.imwrite(path, mask)


def save_overlay(image, mask, path):
    colored = np.zeros_like(image)
    for cls, rgb in C.CLASS_RGB.items():
        colored[mask == cls] = rgb
    cv2.imwrite(path, cv2.cvtColor(cv2.addWeighted(image, 0.6, colored, 0.4, 0), cv2.COLOR_RGB2BGR))


def collect(dataset, auto_dir):
    """(plant, visit, photo, photo path, mask path, origin) of the photos with a contour."""
    out = []
    for ip in sorted(glob.glob(os.path.join(dataset, "plant_*", "visit_*", "*.JPG"))):
        plant = os.path.basename(os.path.dirname(os.path.dirname(ip)))
        visit = os.path.basename(os.path.dirname(ip))
        mname = os.path.splitext(os.path.basename(ip))[0] + "_mask.tif"
        manual = os.path.join(dataset, plant, "dataset", "masks", mname)
        auto = os.path.join(auto_dir, plant, "dataset", "masks", mname)
        if os.path.exists(manual):
            out.append((plant, visit, os.path.basename(ip), ip, manual, "manual"))
        elif os.path.exists(auto):
            out.append((plant, visit, os.path.basename(ip), ip, auto, "sam"))
    return out


def check_output(out_dir, protected):
    o = os.path.normcase(os.path.abspath(out_dir))
    for p in protected:
        p = os.path.normcase(os.path.abspath(p))
        if o == p or o.startswith(p + os.sep):
            raise SystemExit(f"[!] The output cannot be inside {p}")


# ==========================================
# COLOUR
# ==========================================

def plant_color(img, plant):
    """Crop around the plant with L, a, b, chroma, hue and reliability masks."""
    ys, xs = np.nonzero(plant)
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(plant.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(plant.shape[1], xs.max() + pad + 1)
    crop = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), C.BLUR_SIGMA)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    pm = plant[y0:y1, x0:x1]
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    lit = pm & (L >= C.L_MIN)
    in_range = (hue >= C.HUE_VALID[0]) & (hue <= C.HUE_VALID[1])
    reliable = lit & (chroma >= C.C_MIN) & in_range
    pale = (pm & (L >= C.PALE_L) & (chroma >= C.PALE_C[0]) & (chroma < C.PALE_C[1])
            & (hue >= C.PALE_HUE[0]) & (hue < C.PALE_HUE[1]))
    return dict(box=(y0, y1, x0, x1), pm=pm, L=L, a=a, b=b, chroma=chroma, hue=hue,
                lit=lit, reliable=reliable, pale=pale, crop=crop)


def otsu_raw(hue_values):
    lo, hi = C.OTSU_RANGE
    u8 = np.clip((hue_values - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(lo + t / 255.0 * (hi - lo))


def valley_ratio(hue_values, t):
    """Density at the threshold / the smaller of the two peaks (smoothed histogram). < 1 = there is a valley."""
    lo, hi = C.OTSU_RANGE
    hist, edges = np.histogram(hue_values, bins=120, range=(lo, hi))
    hist = np.convolve(hist.astype(float), np.ones(7) / 7, mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    left, right = hist[centers < t], hist[centers >= t]
    if left.size == 0 or right.size == 0:
        return 1.0
    at = hist[np.argmin(np.abs(centers - t))]
    return float(at / max(min(left.max(), right.max()), 1e-9))


def otsu_hue(hue_values, info=None):
    """
    Otsu only if the hue histogram is bimodal (brown peak + green peak with
    a valley at the threshold). With a single peak (healthy plant) Otsu splits
    the green peak in two, so the fixed cut is used.
    """
    if hue_values.size < 1000:
        t, ratio, ok = C.FIXED_CUT, 1.0, False
    else:
        raw = otsu_raw(hue_values)
        ratio = valley_ratio(hue_values, raw)
        ok = ratio < C.VALLEY_MAX and C.OTSU_CLAMP[0] <= raw <= C.OTSU_CLAMP[1]
        t = raw if ok else C.FIXED_CUT
    if info is not None:
        info.update(bimodal=ok, valley=round(ratio, 3))
    return float(t)


def features(col, mask):
    return np.stack([col["a"][mask], col["b"][mask], C.L_WEIGHT * col["L"][mask]], axis=1).astype(np.float32)


def kmeans(x, k, seed, sample=C.SAMPLE, attempts=4):
    rng = np.random.default_rng(seed)
    sub = x[rng.choice(len(x), min(len(x), sample), replace=False)]
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    _, _, centers = cv2.kmeans(sub, k, None, crit, attempts, cv2.KMEANS_PP_CENTERS)
    return centers[np.argsort([centroid_hue(c) for c in centers])]


def assign(x, centers):
    out = np.empty(len(x), np.int32)
    for i in range(0, len(x), 500000):
        d = ((x[i:i + 500000, None, :] - centers[None, :, :]) ** 2).sum(-1)
        out[i:i + 500000] = d.argmin(1)
    return out


def centroid_hue(c):
    return float(np.degrees(np.arctan2(c[1], c[0])))


def cluster_types(centers, cut):
    types = []
    for c in centers:
        hh, cc = centroid_hue(c), float(np.hypot(c[0], c[1]))
        if cc < C.CLUSTER_C_MIN or not (C.HUE_VALID[0] <= hh <= C.HUE_VALID[1]):
            types.append(AMBIG)
        elif abs(hh - cut) < C.MIXED_BAND:
            types.append(MIXED)
        else:
            types.append(BROWN if hh < cut else GREEN)
    return np.array(types)


def finish(col, brown_known, known):
    """Undecided pixels -> class of the nearest decided pixel; then specks."""
    pm = col["pm"]
    if known.any():
        _, (iy, ix) = distance_transform_edt(~known, return_indices=True)
        brown = np.where(known, brown_known, brown_known[iy, ix]) & pm
    else:
        brown = np.zeros_like(pm)
    for _ in range(2):
        for cls_mask, to_brown in ((brown, False), (pm & ~brown, True)):
            n, lab, stats, _ = cv2.connectedComponentsWithStats(cls_mask.astype(np.uint8), connectivity=8)
            small = stats[:, cv2.CC_STAT_AREA] < C.MIN_CLASS_PX
            small[0] = False
            sel = small[lab]
            brown = (brown | sel) if to_brown else (brown & ~sel)
    return brown


def by_clusters(col, centers, types, cut):
    """Rule shared by both K-means methods. Returns (decided brown, decided)."""
    rel, hue, lit = col["reliable"], col["hue"], col["lit"]
    g = np.full(lit.shape, -1, np.int32)
    g[lit] = assign(features(col, lit), centers)
    t = np.where(g >= 0, types[np.maximum(g, 0)], AMBIG)
    t[~lit] = AMBIG
    # clear green / brown: every member of the group, except bluish pixels
    # (reflections) and clearly coloured pixels that strongly contradict the group
    pix_brown = rel & (hue < cut)
    strong = rel & (np.abs(hue - cut) >= 2 * C.MIXED_BAND)
    blue = lit & ~((hue >= C.HUE_VALID[0]) & (hue <= C.HUE_VALID[1]))
    brown = np.zeros(lit.shape, bool)
    known = np.zeros(lit.shape, bool)
    for typ in (GREEN, BROWN):
        sel = (t == typ) & ~blue
        val = np.where(strong, pix_brown, typ == BROWN)
        brown[sel] = val[sel]
        known |= sel
    sel = (t == MIXED) & rel        # mixed: pixel by pixel
    brown[sel] = pix_brown[sel]
    known |= sel
    brown |= col["pale"]
    known |= col["pale"]
    return brown & known, known


def classify(col, method, ctx):
    rel, pale, hue = col["reliable"], col["pale"], col["hue"]
    info = {}
    if method in ("fixed", "otsu"):
        t = C.FIXED_CUT if method == "fixed" else ctx["otsu"]
        known = rel | pale
        brown = (rel & (hue < t)) | pale
        info["threshold"] = t
    elif method == "kmeans":
        centers, types, t = ctx["palette"]
        brown, known = by_clusters(col, centers, types, t)
        info["threshold"] = t
    elif method == "kmeans_otsu":
        # Global palette + Otsu cut of this photo (if bimodal; otherwise 100).
        # (Per-photo K-means was tried and discarded: on healthy plants no
        # group comes out brown and small spots are lost.)
        t = ctx["otsu"]
        centers, types_global, _ = ctx["palette"]
        types = types_global if ctx.get("edited") else cluster_types(centers, t)
        brown, known = by_clusters(col, centers, types, t)
        info["threshold"] = t
        info["centroids"] = [(round(centroid_hue(c), 1), int(ty)) for c, ty in zip(centers, types)]
    else:
        raise ValueError(method)
    return finish(col, brown, known), info


def global_palette(records, k, seed, edited_path=None):
    if edited_path and os.path.exists(edited_path):
        with open(edited_path) as f:
            pal = json.load(f)
        inv = {v: k_ for k_, v in TYPE_NAMES.items()}
        centers = np.array([p["centroid_a_b_Lweighted"] for p in pal["colors"]], np.float32)
        types = np.array([inv[p["class"]] for p in pal["colors"]])
        return centers, types, float(pal["hue_threshold"]), True
    rng = np.random.default_rng(seed)
    xs, hues = [], []
    for col in records:
        x = features(col, col["lit"])
        xs.append(x[rng.choice(len(x), min(len(x), C.GLOBAL_SAMPLE), replace=False)])
        hv = col["hue"][col["reliable"]]
        hues.append(hv[rng.choice(len(hv), min(len(hv), C.GLOBAL_SAMPLE), replace=False)])
    x = np.concatenate(xs)
    t = otsu_hue(np.concatenate(hues))
    centers = kmeans(x, k, seed, sample=len(x), attempts=6)
    return centers, cluster_types(centers, t), t, False


def lab_to_rgb(a, b, L):
    px = np.uint8([[[np.clip(L, 0, 255), np.clip(a + 128, 0, 255), np.clip(b + 128, 0, 255)]]])
    return cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0]


# ==========================================
# FIGURES
# ==========================================

def label_tile(t, text):
    cv2.rectangle(t, (0, 0), (len(text) * 11 + 10, 24), (255, 255, 255), -1)
    cv2.putText(t, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (11, 11, 11), 1, cv2.LINE_AA)
    return t


def method_panel(col, labels_by_method, path, width=420):
    crop = col["crop"]
    s = width / float(crop.shape[1])
    size = (width, max(1, int(crop.shape[0] * s)))
    base = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    tiles = [label_tile(base.copy(), "photo")]
    for m in METHODS:
        lab = cv2.resize(labels_by_method[m], size, interpolation=cv2.INTER_NEAREST)
        o = base.copy()
        for cls, rgb in C.CLASS_RGB.items():
            sel = lab == cls
            o[sel] = (0.4 * o[sel] + 0.6 * np.array(rgb)).astype(np.uint8)
        tiles.append(label_tile(o, m))
    cv2.imwrite(path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def zoom_panel(col, labels_by_method, path, size=480):
    """Full-resolution crop where the methods differ the most."""
    diff = np.zeros(col["pm"].shape, np.float32)
    for m in METHODS[1:]:
        diff += (labels_by_method[m] != labels_by_method["fixed"])
    diff += (labels_by_method["kmeans"] != labels_by_method["kmeans_otsu"])
    sm = cv2.blur(diff, (size // 2, size // 2))
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    H, W = diff.shape
    y0 = int(np.clip(cy - size // 2, 0, max(0, H - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, W - size)))
    base = col["crop"][y0:y0 + size, x0:x0 + size]
    tiles = [label_tile(base.copy(), "photo")]
    for m in METHODS:
        lab = labels_by_method[m][y0:y0 + size, x0:x0 + size]
        o = base.copy()
        for cls, rgb in C.CLASS_RGB.items():
            sel = lab == cls
            o[sel] = (0.55 * o[sel] + 0.45 * np.array(rgb)).astype(np.uint8)
        tiles.append(label_tile(o, m))
    cv2.imwrite(path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


TYPE_STYLE = {GREEN: ("^", "#008a17"), BROWN: ("v", "#8a4b14"), MIXED: ("D", "#f2a600"), AMBIG: ("x", "#52514e")}


def hist_figure(col, ctx, info_ko, title, path):
    plt = _plt()
    h = col["hue"][col["reliable"]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(h, bins=120, range=C.OTSU_RANGE, color="#9dc8f7", edgecolor="none")
    ax.axvline(C.FIXED_CUT, color="#52514e", ls="--", lw=1.5, label=f"fixed {C.FIXED_CUT:.0f}°")
    raw = otsu_raw(h) if h.size else C.FIXED_CUT
    ax.axvline(raw, color="#f47230", lw=2, label=f"Otsu {raw:.1f}°" + ("" if abs(raw - ctx["otsu"]) < 1e-6 else " (not bimodal: not used)"))
    ymax = ax.get_ylim()[1]
    seen = set()
    for hh, ty in info_ko.get("centroids", []):
        if not (C.OTSU_RANGE[0] <= hh <= C.OTSU_RANGE[1]):
            continue
        mk, colr = TYPE_STYLE[ty]
        ax.plot([hh], [ymax * 0.92], marker=mk, ms=9, ls="none", color=colr, markeredgecolor="white",
                label=None if ty in seen else f"K-means group {TYPE_NAMES[ty]}")
        seen.add(ty)
    ax.set_xlabel("Lab hue h_ab (degrees): brown ← → green")
    ax.set_ylabel("pixels")
    ax.set_title(title, fontsize=9, color="#0b0b0b")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def palette_figure(centers, types, t, path, edited):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(1.3 * len(centers), 2.3))
    for i, (c, ty) in enumerate(zip(centers, types)):
        rgb = lab_to_rgb(c[0], c[1], c[2] / C.L_WEIGHT) / 255.0
        ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=rgb))
        ax.text(i + 0.46, -0.15, f"{i}: {TYPE_NAMES[int(ty)]}\n{centroid_hue(c):.0f}°  C {np.hypot(c[0], c[1]):.0f}",
                ha="center", va="top", fontsize=8, color="#0b0b0b")
    ax.set_xlim(-0.1, len(centers))
    ax.set_ylim(-0.75, 1.05)
    ax.axis("off")
    ax.set_title(f"Global K-means palette (k={len(centers)})"
                 + (" - edited by hand" if edited else f" - cut by global Otsu {t:.1f}°"),
                 fontsize=9, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def series_figure(rows, path):
    """% brown per visit, one small chart per plant, one line per method."""
    plt = _plt()
    colors = {"fixed": "#257de0", "otsu": "#f47230", "kmeans": "#00b894", "kmeans_otsu": "#f2a600"}
    markers = {"fixed": "o", "otsu": "s", "kmeans": "D", "kmeans_otsu": "^"}
    plants = sorted({r["plant"] for r in rows})
    visits = sorted({r["visit"] for r in rows})
    vlabels = [v.replace("visit_2026-", "") for v in visits]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6), sharey=True)
    for ax, plant in zip(axs.ravel(), plants):
        for m in METHODS:
            y = []
            for v in visits:
                r = [x for x in rows if x["plant"] == plant and x["visit"] == v]
                y.append(r[0][f"brown_{m}"] if r else np.nan)
            ax.plot(range(len(visits)), y, color=colors[m], lw=2, marker=markers[m], ms=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=m)
        ax.set_title(plant, fontsize=10, color="#0b0b0b")
        ax.set_xticks(range(len(visits)))
        ax.set_xticklabels(vlabels, fontsize=8, color="#52514e")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("% brown in the plant", color="#52514e")
    axs[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Percentage of brown pixels per visit and method (table: per_image_summary.csv)",
                 fontsize=11, color="#0b0b0b")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ==========================================
# MAIN
# ==========================================

def main():
    ap = argparse.ArgumentParser(description="Green / brown with Otsu and K-means")
    ap.add_argument("--dataset", default=os.path.join(ROOT, "plant_dataset"))
    ap.add_argument("--auto", default=os.path.join(ROOT, "leaf_autolabel_sam_trial"),
                    help="Folder with the SAM masks (read only)")
    ap.add_argument("--output", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--method", default="kmeans_otsu", choices=METHODS,
                    help="Method used to write the final masks")
    ap.add_argument("--edited-palette", dest="edited_palette", action="store_true",
                    help="Use outputs/kmeans_palette.json (edited by hand) instead of recomputing it")
    args = ap.parse_args()
    check_output(args.output, [args.dataset, args.auto])

    items = collect(args.dataset, args.auto)
    print(f"[*] {len(items)} photos ({sum(i[5] == 'manual' for i in items)} with a manual contour, "
          f"{sum(i[5] == 'sam' for i in items)} with a SAM contour). They are only read.")
    dirs = {k: os.path.join(args.output, k) for k in ("panels", "zoom", "histograms")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    t0 = time.time()
    records = []
    for plant, visit, fname, ip, mp, origin in items:
        img, profile = read_image(ip)
        pm = read_mask(mp) > 0
        records.append((plant, visit, fname, origin, img, profile, pm, plant_color(img, pm)))
    print(f"[*] Colour read in {time.time() - t0:.0f} s")

    pal_path = os.path.join(args.output, "kmeans_palette.json")
    centers, types, t_glob, edited = global_palette(
        [r[7] for r in records], C.K_GLOBAL, C.SEED, pal_path if args.edited_palette else None)
    if not edited:
        with open(pal_path, "w") as f:
            json.dump({"note": "Change 'class' (green / brown / mixed / ambiguous) and run "
                               "with --edited-palette",
                       "hue_threshold": t_glob,
                       "colors": [{"id": i, "lab_hue": round(centroid_hue(c), 1),
                                   "chroma": round(float(np.hypot(c[0], c[1])), 1),
                                   "rgb": [int(v) for v in lab_to_rgb(c[0], c[1], c[2] / C.L_WEIGHT)],
                                   "class": TYPE_NAMES[int(ty)],
                                   "centroid_a_b_Lweighted": [round(float(v), 3) for v in c]}
                                  for i, (c, ty) in enumerate(zip(centers, types))]}, f, indent=2)
    palette_figure(centers, types, t_glob, os.path.join(args.output, "kmeans_palette.png"), edited)
    print(f"[*] Global K-means palette ({'edited' if edited else f'global Otsu cut {t_glob:.1f}'}): "
          + ", ".join(f"{centroid_hue(c):.0f}°={TYPE_NAMES[int(ty)]}" for c, ty in zip(centers, types)))

    rows = []
    for plant, visit, fname, origin, img, profile, pm, col in records:
        oinfo = {}
        ctx = {"otsu": otsu_hue(col["hue"][col["reliable"]], oinfo), "palette": (centers, types, t_glob), "edited": edited}
        y0, y1, x0, x1 = col["box"]
        labels, infos = {}, {}
        for m in METHODS:
            brown, info = classify(col, m, ctx)
            lab = np.zeros(col["pm"].shape, np.uint8)
            lab[col["pm"]] = 1
            lab[brown] = 2
            labels[m], infos[m] = lab, info
        n = max(int(col["pm"].sum()), 1)
        blue = col["lit"] & ~((col["hue"] >= C.HUE_VALID[0]) & (col["hue"] <= C.HUE_VALID[1]))
        row = {"plant": plant, "visit": visit, "file": fname, "contour": origin,
               "otsu_threshold": round(ctx["otsu"], 1), "bimodal": "yes" if oinfo["bimodal"] else "no",
               "valley_peak": oinfo["valley"],
               "brown_previous_rule": round(100.0 * np.count_nonzero(
                   col["pm"] & (col["L"] >= C.L_MIN) & (col["chroma"] >= C.C_MIN) & (col["hue"] < 100)) / n, 2),
               "bluish_reflection": round(100.0 * np.count_nonzero(blue) / n, 2)}
        for m in METHODS:
            row[f"brown_{m}"] = round(100.0 * np.count_nonzero(labels[m] == 2) / n, 2)
        for i, m1 in enumerate(METHODS):
            for m2 in METHODS[i + 1:]:
                row[f"agreement_{m1}_vs_{m2}"] = round(
                    100.0 * np.count_nonzero((labels[m1] == labels[m2]) & col["pm"]) / n, 2)
        rows.append(row)
        stem = f"{plant}_{os.path.splitext(fname)[0]}"
        method_panel(col, labels, os.path.join(dirs["panels"], f"{stem}_methods.jpg"))
        zoom_panel(col, labels, os.path.join(dirs["zoom"], f"{stem}_zoom.jpg"))
        hist_figure(col, ctx, infos["kmeans_otsu"], f"{plant} {visit}",
                    os.path.join(dirs["histograms"], f"{stem}_hue.png"))

        full = np.zeros(pm.shape, np.uint8)
        full[y0:y1, x0:x1] = labels[args.method]
        root = os.path.join(args.output, f"masks_{args.method}", plant, "dataset")
        os.makedirs(os.path.join(root, "masks"), exist_ok=True)
        os.makedirs(os.path.join(root, "overlays"), exist_ok=True)
        base = os.path.splitext(fname)[0]
        save_mask(full, os.path.join(root, "masks", base + "_mask.tif"), profile)
        save_overlay(img, full, os.path.join(root, "overlays", base + "_overlay.jpg"))
        print(f"[+] {plant} {visit[6:]} ({origin}): cut {ctx['otsu']:.1f}{'(Otsu)' if oinfo['bimodal'] else '(fixed)'} | before {row['brown_previous_rule']:.1f}% | "
              + " | ".join(f"{m} {row[f'brown_{m}']:.1f}%" for m in METHODS), flush=True)

    with open(os.path.join(args.output, "per_image_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    series_figure(rows, os.path.join(args.output, "brown_per_visit.png"))
    print("\n=== Mean agreement between methods (% of plant pixels with the same class) ===")
    for k in [k for k in rows[0] if k.startswith("agreement_")]:
        print(f"    {k[len('agreement_'):]:28s} {np.mean([r[k] for r in rows]):6.2f}%")
    print(f"\n[OK] Outputs in {args.output} (final masks: masks_{args.method})")


if __name__ == "__main__":
    main()
