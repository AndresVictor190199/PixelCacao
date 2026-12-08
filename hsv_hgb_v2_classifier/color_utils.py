"""
Colour and I/O utilities for the HSV HistGradientBoosting v2 classifier.

Only the helpers that autolabel_color_hsv_v2.py needs, with the exact same
behaviour as the modules they come from:

  - Image / mask I/O in the format of the SAM labeler (uint8 GeoTIFF masks,
    1 band, LZW; overlays with the labeler colours).
  - plant_color(): smoothed crop around the plant with Lab (L, a, b,
    chroma, hue) and HSV channels plus the reliability masks.
  - Hue-range rule 22/35 (brown / yellow / green), used as a reference
    in the LOPO evaluation and for the per-photo metrics.
  - finish(): class propagation and cleaning of small specks.
  - drop_marker(): removes the marker stick / stones from SAM contours.
  - metrics(), tint(), label_tile() and series_figure() for the reports.

Classes: 0 background, 1 green, 2 brown (necrosis / dry tissue), 3 yellow
(chlorosis).
"""

import os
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

GREEN, BROWN, YELLOW = 1, 2, 3
CLASS_NAMES = {GREEN: "green", BROWN: "brown", YELLOW: "yellow"}


class C:
    # --- plant crop (Lab) ---
    BLUR_SIGMA = 1.5
    L_MIN = 45                  # OpenCV L (0-255); below = shadow
    C_MIN = 8.0                 # minimum chroma to trust the hue of a pixel
    HUE_VALID = (15.0, 175.0)   # Lab hue outside this range = bluish (tarp / sky reflection)
    PALE_L = 150                # bleached dry leaf: high L ...
    PALE_C = (3.0, 8.0)         # ... low chroma ...
    PALE_HUE = (40.0, 95.0)     # ... but warm
    # --- HSV hue ranges (OpenCV H 0-179) ---
    S_MIN = 40
    V_MIN = 55
    H_FOLIAGE = (5, 95)
    H_BROWN_MAX = 22            # 5-22 brown
    H_YELLOW_MAX = 35           # 22-35 yellow, 35-95 green
    H_TARP = (100, 135)
    MARKER_TOP = 0.85           # bottom strip of the frame (stone marker)
    # --- cleaning ---
    MIN_CLASS_PX = 400
    CLASS_RGB = {GREEN: (0, 255, 0), BROWN: (255, 140, 0), YELLOW: (255, 255, 0)}   # labeler colours


# ==========================================
# I/O (same format as sam_cacao_labeler_3class.py)
# ==========================================

def read_image(path):
    """RGB uint8 image and its rasterio profile (None if rasterio cannot read it)."""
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


def check_output(out_dir, protected):
    """Abort if out_dir is (inside) one of the protected input folders."""
    o = os.path.normcase(os.path.abspath(out_dir))
    for p in protected:
        p = os.path.normcase(os.path.abspath(p))
        if o == p or o.startswith(p + os.sep):
            raise SystemExit(f"[!] The output cannot be inside {p}")


# ==========================================
# COLOUR
# ==========================================

def range_class(H):
    """Class from the HSV hue ranges (only meaningful inside the foliage)."""
    return np.where(H < C.H_BROWN_MAX, BROWN, np.where(H < C.H_YELLOW_MAX, YELLOW, GREEN)).astype(np.uint8)


def plant_color(img, plant):
    """
    Smoothed crop around the plant (sigma BLUR_SIGMA) with:
      Lab: L, a, b (a, b centred on 0), chroma, hue (degrees)
      HSV: H, S, V (OpenCV scale)
      masks: pm (plant), foliage (HSV rule), tarp (blue reflections),
             pale_dry (bleached dry leaf), rcls (hue-range class)
    """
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
    pale = (pm & (L >= C.PALE_L) & (chroma >= C.PALE_C[0]) & (chroma < C.PALE_C[1])
            & (hue >= C.PALE_HUE[0]) & (hue < C.PALE_HUE[1]))
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    H, S, V = (hsv[..., i].astype(np.int16) for i in range(3))
    hue_ok = (H >= C.H_FOLIAGE[0]) & (H <= C.H_FOLIAGE[1])
    return dict(
        box=(y0, y1, x0, x1), pm=pm, crop=crop,
        L=L, a=a, b=b, chroma=chroma, hue=hue,
        H=H, S=S, V=V,
        foliage=pm & hue_ok & (S >= C.S_MIN) & (V >= C.V_MIN),
        tarp=pm & (H >= C.H_TARP[0]) & (H <= C.H_TARP[1]) & (S >= C.S_MIN) & (V >= C.V_MIN),
        pale_dry=pale & (S < C.S_MIN),                                 # bleached dry leaf -> brown
        rcls=range_class(H),
    )


def drop_marker(pm):
    """
    Marker stick and stones (always in the bottom strip of the frame): the
    loose regions starting below MARKER_TOP of the height are removed. The
    main plant region is never removed. Only for automatic contours.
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


def propagate(pm, known):
    """Every plant pixel takes the class of the nearest decided pixel."""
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


def classify_hue_ranges(col):
    """Reference rule: foliage by hue range 22/35, bleached dry leaf -> brown, rest propagated."""
    fol, rcls = col["foliage"], col["rcls"]
    known = np.zeros(fol.shape, np.uint8)
    known[fol] = rcls[fol]
    known[col["pale_dry"]] = BROWN
    known[~col["pm"]] = 0
    return finish(col["pm"], known)


# ==========================================
# METRICS
# ==========================================

def metrics(col, lab, img_shape):
    """Per-photo composition (% of the plant per class) and colour indices."""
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


def label_tile(t, text):
    cv2.rectangle(t, (0, 0), (len(text) * 11 + 10, 24), (255, 255, 255), -1)
    cv2.putText(t, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (11, 11, 11), 1, cv2.LINE_AA)
    return t


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


SERIES = {GREEN: ("#2e9e44", "green"), YELLOW: ("#e0b400", "yellow (chlorosis)"), BROWN: ("#8a4b14", "brown (necrosis)")}


def series_figure(rows, path):
    """Plant composition per visit: 100% stacked bars green / yellow / brown, one chart per plant."""
    plt = _plt()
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
        ax.set_xticklabels([v.replace("visit_", "")[5:] for v in visits], fontsize=8, color="#52514e")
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
