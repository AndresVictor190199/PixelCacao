"""
Plant contour model v3 for cacao seedlings (HistGradientBoosting plant /
background on colour and texture features).

In hsv_hgb_v2_classifier it gives the coarse plant mask that
leaf_autolabel_sam.py refines; autolabel_color_hsv_v2.py imports it.
Run on its own, it produces masks with the SAME format as the SAM labeler
(sam_cacao_labeler_3class.py):

    <plant>/dataset/masks/<photo>_mask.tif      uint8, 1 band, LZW
        0 = background, 1 = green (healthy leaf), 2 = brown (damaged leaf)
    <plant>/dataset/overlays/<photo>_overlay.jpg  (same colours as the labeler)

so they can be opened and corrected directly in the labeler.

What is kept from v3 (adapted to plants on the blue tarp):
  1. Illumination correction (flat-field) and vignetting area excluded.
  2. Per-image colour normalisation (a, b relative to the median).
  3. Colour and texture features: Lab, chroma, Lab hue, excess green,
     blue fraction, local deviation, top-hat, contrast, Hessian
     (stems and petioles = thin ridges/valleys), coherence.
  4. Histogram gradient boosting (scikit-learn) plant / background,
     trained with the manual masks (class 1 and 2 both count as plant).
  5. Sampling: no background examples stuck to the manual border, and
     oversampling of the hard background close to the plant (grey pot,
     dark soil between leaves).
  6. Post-processing: guided filter, hysteresis, cleaning that keeps
     elongated components (stems), filling of small holes.
  7. Threshold calibration with LEAVE-ONE-PLANT-OUT cross-validation
     (no photo of the evaluated plant is used for training).

What is new for leaves:
  8. Green / brown split inside the plant using the Lab hue
     (h_ab = atan2(b*, a*)): green ~120-140 degrees, yellow ~90, brown /
     dry ~60-80. Default cut 100 degrees (--hue-cut). Pixels without a
     reliable colour (dark shadow) take the class of their neighbourhood,
     very pale ones (bleached dry leaf) count as brown, and small specks
     of each class are removed.
     The current manual masks only have class 1, so this part is a colour
     rule (like pipeline/19_color_severity.py in this repository, but in
     Lab) and not something learned.

Safety: the program ONLY READS the dataset folder. Everything is written to
--output, which cannot be inside the dataset. Photos that already have a
manual mask are not labelled (they are only used for training and evaluation).

Standalone usage (from the hsv_hgb_v2_classifier folder; the v2 classifier
does not need these commands):

  # 1) Train + per-plant cross-validation (CPU, ~1-3 min)
  python leaf_autolabel_v3.py train --output outputs/leaf_autolabel_v3

  # 2) Label the photos without a manual mask
  python leaf_autolabel_v3.py label --output outputs/leaf_autolabel_v3
"""

import os
import sys
import csv
import glob
import json
import time
import argparse
import traceback

import cv2
import numpy as np

try:
    import rasterio
except ImportError:
    rasterio = None

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


# ==========================================
# 1. CONFIGURATION
# ==========================================

class C:
    MODEL_FILENAME = "leaf_model_v3.joblib"
    REPORT_FILENAME = "autolabel_report.csv"

    SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

    CLASS_BACKGROUND = 0
    CLASS_GREEN = 1     # healthy leaf (as in the SAM labeler)
    CLASS_BROWN = 2     # damaged leaf
    CLASS_RGB = {1: (0, 255, 0), 2: (255, 140, 0)}   # labeler colours

    # Analysis scale: longest side in px (5280 -> 1320, factor 4)
    WORK_SIDE = 1320

    # Illumination (flat-field) as in v3
    ILLUM_SIDE = 256
    ILLUM_KERNEL_FRAC = 0.15
    VIGNETTE_RATIO = 0.55

    # Scales (analysis px)
    TEXTURE_WINDOWS = (5, 15, 41)
    TOPHAT_RADII = (7, 21)
    CONTEXT_WINDOWS = (41, 121)
    RIDGE_SIGMAS = (1.0, 2.0, 4.0)
    BLOB_SIGMAS = (4.0, 8.0)
    TENSOR_SIGMA = 4.0

    # Per-image sampling
    POS_PER_IMAGE = 15000
    NEG_PER_IMAGE = 30000
    IGNORE_BAND = 2             # analysis px without background next to the manual border
    HARD_RING = 41              # ring around the plant = hard background
    THIN_OPEN = 5

    HGB = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
               min_samples_leaf=100, l2_regularization=1.0,
               early_stopping=True, validation_fraction=0.1,
               n_iter_no_change=20, random_state=0)

    # Post-processing (analysis px)
    GUIDED_RADIUS = 2
    GUIDED_EPS = 1e-3
    UPSAMPLE_RADIUS = 2
    GRID_HIGH = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    GRID_OFFSETS = (0.0, 0.15, 0.3)
    DEFAULT_HIGH = 0.6
    DEFAULT_LOW = 0.35
    MIN_COMPONENT = 40          # ~640 px of the original photo
    MIN_STEM_LENGTH = 25        # small elongated component (stem) is kept
    ELONGATION = 4.0
    MAX_HOLE = 25               # leaf holes (pitting) that get filled

    # Green / brown (original photo)
    HUE_CUT = 100.0             # h_ab degrees: below = brown
    COLOR_BLUR_SIGMA = 1.5
    RELIABLE_L_MIN = 45         # OpenCV L (0-255): darker = shadow
    RELIABLE_C_MIN = 8.0        # minimum chroma to trust the hue
    PALE_L_MIN = 150            # pale and low chroma = bleached dry leaf
    VOTE_WINDOW = 31            # neighbourhood for pixels without a reliable colour
    MIN_CLASS_PX = 400          # smaller specks of one class are moved to the other

    UNSEEN_FEATURES = 2
    WORKERS = 6


def _ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


# ==========================================
# 2. READ / WRITE (SAM labeler format)
# ==========================================

def read_image(path):
    """Same as the labeler: rasterio first (no EXIF rotation), then OpenCV."""
    profile, img = None, None
    if rasterio is not None:
        try:
            with rasterio.open(path) as src:
                profile = src.profile
                if src.count >= 3:
                    img = np.dstack((src.read(1), src.read(2), src.read(3)))
                else:
                    b = src.read(1)
                    img = np.dstack((b, b, b))
        except Exception:
            img, profile = None, None
    if img is None:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            return None, None
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return np.ascontiguousarray(img), profile


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None and rasterio is not None:
        try:
            with rasterio.open(path) as src:
                m = src.read(1)
        except Exception:
            return None
    if m is None:
        return None
    if m.ndim == 3:
        m = m[..., 0]
    m = m.astype(np.uint8)
    m[m > C.CLASS_BROWN] = 0
    return m


def save_mask(mask, path, profile=None):
    """Copy of sam_cacao_labeler.save_mask."""
    mask = mask.astype(np.uint8)
    if profile and rasterio is not None:
        profile = profile.copy()
        profile.pop("photometric", None)
        profile.update(driver="GTiff", dtype=rasterio.uint8, count=1, compress="lzw")
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(mask, 1)
    else:
        cv2.imwrite(path, mask)


def save_overlay(image, mask, path):
    """Copy of sam_cacao_labeler.save_overlay."""
    colored = np.zeros_like(image)
    for cls, rgb in C.CLASS_RGB.items():
        colored[mask == cls] = rgb
    over = cv2.addWeighted(image, 0.6, colored, 0.4, 0)
    cv2.imwrite(path, cv2.cvtColor(over, cv2.COLOR_RGB2BGR))


def mask_filename(image_filename):
    return os.path.splitext(image_filename)[0] + "_mask.tif"


def overlay_filename(image_filename):
    return os.path.splitext(image_filename)[0] + "_overlay.jpg"


def scan_dataset(root):
    """
    List of dict(plant, visit, file, path, manual_mask) for
    <root>/<plant>/<visit>/<photo>. A photo counts as labelled if there is
    a mask of it anywhere under <root>/<plant>/dataset/.
    """
    items = []
    for plant_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(plant_dir):
            continue
        plant = os.path.basename(plant_dir)
        manual = {}
        for mp in glob.glob(os.path.join(plant_dir, "dataset", "**", "*_mask.tif"), recursive=True):
            manual.setdefault(os.path.basename(mp), mp)
        for visit_dir in sorted(glob.glob(os.path.join(plant_dir, "*"))):
            visit = os.path.basename(visit_dir)
            if not os.path.isdir(visit_dir) or visit in ("dataset", "metadata"):
                continue
            for f in sorted(os.listdir(visit_dir)):
                if f.startswith(".") or not f.lower().endswith(C.SUPPORTED_EXTENSIONS):
                    continue
                items.append({"plant": plant, "visit": visit, "file": f,
                              "path": os.path.join(visit_dir, f),
                              "manual_mask": manual.get(mask_filename(f))})
    return items


def check_output(dataset, output):
    d = os.path.normcase(os.path.abspath(dataset))
    s = os.path.normcase(os.path.abspath(output))
    if s == d or s.startswith(d + os.sep) or d.startswith(s + os.sep):
        raise SystemExit("[!] --output cannot be inside the dataset (nor the other way round): "
                         "this program does not write into the dataset.")


# ==========================================
# 3. FEATURES (from v3, adapted)
# ==========================================

def resize_to_work(img):
    h, w = img.shape[:2]
    s = min(1.0, C.WORK_SIDE / float(max(h, w)))
    small = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                       interpolation=cv2.INTER_AREA)
    return small, s


def illumination(lum):
    h, w = lum.shape
    s = C.ILLUM_SIDE / float(max(h, w))
    small = cv2.resize(lum, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    k = int(max(small.shape) * C.ILLUM_KERNEL_FRAC) | 1
    s8 = np.clip(small, 0, 255).astype(np.uint8)
    med = cv2.GaussianBlur(cv2.medianBlur(s8, k).astype(np.float32), (0, 0), k / 4.0)
    return np.maximum(cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR), 1.0)


def valid_area(small_rgb):
    """False in the vignetting (dark illumination area connected to the border)."""
    lum = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    ill = illumination(lum)
    dark = (ill < C.VIGNETTE_RATIO * float(np.median(ill))).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]
    return ~np.isin(labels, border)


def hessian_eigs(img, sigma):
    g = cv2.GaussianBlur(img, (0, 0), sigma)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4.0
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4.0
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4.0
    s2 = sigma * sigma
    dxx, dyy, dxy = dxx * s2, dyy * s2, dxy * s2
    tmp = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy ** 2)
    mu1 = 0.5 * (dxx + dyy + tmp)
    mu2 = 0.5 * (dxx + dyy - tmp)
    swap = np.abs(mu1) > np.abs(mu2)
    return np.where(swap, mu2, mu1), np.where(swap, mu1, mu2)


def local_std(x, win):
    m = cv2.blur(x, (win, win))
    m2 = cv2.blur(x * x, (win, win))
    return np.sqrt(np.maximum(m2 - m * m, 0))


def compute_features(small_rgb, valid):
    """(h, w, F) float32, guide (corrected luminance 0-1) and names."""
    rgb = small_rgb.astype(np.float32)
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = lab[..., 0]
    ln = lum / illumination(lum)
    med_ln = float(np.median(ln[valid])) if valid.any() else 1.0
    ln = np.where(valid, ln, med_ln).astype(np.float32)

    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    am = float(np.median(a[valid])) if valid.any() else 0.0
    bm = float(np.median(b[valid])) if valid.any() else 0.0
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    r, g, bl = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    tot = r + g + bl + 1.0

    feats = [
        ("L_corr", ln),
        ("L_abs", lum / 255.0),
        ("a", a),
        ("b", b),
        ("a_rel", a - am),
        ("b_rel", b - bm),
        ("chroma", np.sqrt(a * a + b * b)),
        ("lab_hue", np.degrees(np.arctan2(b, a))),
        ("saturation", hsv[..., 1] / 255.0),
        ("excess_green", (2 * g - r - bl) / tot),
        ("blue_fraction", bl / tot),
        ("red_fraction", r / tot),
    ]
    for win in C.TEXTURE_WINDOWS:
        feats.append((f"texture_{win}", np.log1p(100.0 * local_std(ln, win))))
    for win in (5, 15):
        feats.append((f"blue_texture_{win}", local_std(bl / tot, win)))
    for rad in C.TOPHAT_RADII:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * rad + 1, 2 * rad + 1))
        feats.append((f"dark_tophat_{rad}", cv2.morphologyEx(ln, cv2.MORPH_BLACKHAT, k)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * C.TOPHAT_RADII[-1] + 1,) * 2)
    feats.append(("bright_tophat", cv2.morphologyEx(ln, cv2.MORPH_TOPHAT, k)))
    for win in C.CONTEXT_WINDOWS:
        feats.append((f"contrast_{win}", ln - cv2.blur(ln, (win, win))))
        feats.append((f"blue_context_{win}", cv2.blur(bl / tot, (win, win))))

    valley = np.zeros_like(ln)
    crest = np.zeros_like(ln)
    for s in C.RIDGE_SIGMAS:
        l1, l2 = hessian_eigs(ln, s)
        valley = np.maximum(valley, np.maximum(l2, 0))
        crest = np.maximum(crest, np.maximum(-l2, 0))
    blob = np.zeros_like(ln)
    for s in C.BLOB_SIGMAS:
        l1, l2 = hessian_eigs(ln, s)
        both = (l1 > 0) & (l2 > 0)
        blob = np.maximum(blob, np.where(both, np.sqrt(np.abs(l1 * l2)), 0))
    feats += [("valley", valley), ("bright_ridge", crest), ("dark_blob", blob)]

    gx = cv2.Sobel(ln, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ln, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), C.TENSOR_SIGMA)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), C.TENSOR_SIGMA)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), C.TENSOR_SIGMA)
    tr = jxx + jyy
    feats.append(("coherence", np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (tr + 1e-6)))
    feats.append(("gradient_energy", np.log1p(100.0 * tr)))

    names = [n for n, _ in feats]
    stack = np.stack([f.astype(np.float32) for _, f in feats], axis=-1)
    guide = np.clip(ln / 2.0, 0, 1).astype(np.float32)
    return stack, guide, names


# ==========================================
# 4. POST-PROCESSING (from v3)
# ==========================================

def guided_filter(guide, p, radius, eps):
    k = (2 * radius + 1, 2 * radius + 1)

    def mean(x):
        return cv2.boxFilter(x, -1, k, normalize=True, borderType=cv2.BORDER_REFLECT)

    mi, mp = mean(guide), mean(p)
    cov = mean(guide * p) - mi * mp
    var = mean(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return mean(a) * guide + mean(b)


def hysteresis(p, t_low, t_high):
    n, lab = cv2.connectedComponents((p >= t_low).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(lab[p >= t_high])] = True
    keep[0] = False
    return keep[lab]


def fill_small_holes(mask, max_area):
    inv = (mask == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    small = stats[:, cv2.CC_STAT_AREA] < max_area
    small[border] = False
    small[0] = False
    out = mask.astype(bool).copy()
    out[small[lab] & (inv > 0)] = True
    return out


def clean_topology(mask):
    """3x3 closing, removes specks except elongated ones (stems), fills holes."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= C.MIN_COMPONENT
    keep[0] = False
    for i in range(1, n):
        if keep[i] or areas[i] < 5:
            continue
        x, y, w, h = (int(v) for v in stats[i, :4])
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]).astype(np.float64)))
        length = max(float(np.sqrt(12.0 * max(ev[-1], 0.0))), 1.0)
        if length >= C.MIN_STEM_LENGTH and length / max(areas[i] / length, 1e-6) >= C.ELONGATION:
            keep[i] = True
    return fill_small_holes(keep[lab], C.MAX_HOLE)


def upsample_mask(m_small, guide, width, height):
    m = m_small.astype(np.uint8)
    soft = guided_filter(guide, m.astype(np.float32), C.UPSAMPLE_RADIUS, C.GUIDED_EPS)
    up = cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR) >= 0.5
    thin = m.astype(bool) & ~(cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(3)) > 0)
    if thin.any():
        up |= cv2.resize(thin.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    return up


# ==========================================
# 5. GREEN / BROWN
# ==========================================

def split_green_brown(img, plant, hue_cut=None):
    """0/1/2 labels at full resolution from the plant mask."""
    hue_cut = C.HUE_CUT if hue_cut is None else hue_cut
    out = np.zeros(plant.shape, dtype=np.uint8)
    if not plant.any():
        return out
    ys, xs = np.nonzero(plant)
    pad = C.VOTE_WINDOW + 4
    y0, y1 = max(0, ys.min() - pad), min(plant.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(plant.shape[1], xs.max() + pad + 1)
    pm = plant[y0:y1, x0:x1]
    crop = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), C.COLOR_BLUR_SIGMA)

    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    chroma = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))

    reliable = pm & (L >= C.RELIABLE_L_MIN) & (chroma >= C.RELIABLE_C_MIN)
    pale = pm & ~reliable & (L >= C.PALE_L_MIN)
    brown = (reliable & (hue < hue_cut)) | pale
    known = reliable | pale

    # Shadows: neighbourhood vote among the pixels with a reliable colour
    k = (C.VOTE_WINDOW, C.VOTE_WINDOW)
    num = cv2.boxFilter(brown.astype(np.float32), -1, k, normalize=False)
    den = cv2.boxFilter(known.astype(np.float32), -1, k, normalize=False)
    vote = num / np.maximum(den, 1.0)
    brown = np.where(known, brown, vote > 0.5) & pm

    # Specks: small components of each class are moved to the other
    for _ in range(2):
        for cls_mask, flip_to_brown in ((brown, False), (pm & ~brown, True)):
            n, lab_c, stats, _ = cv2.connectedComponentsWithStats(cls_mask.astype(np.uint8), connectivity=8)
            small = stats[:, cv2.CC_STAT_AREA] < C.MIN_CLASS_PX
            small[0] = False
            sel = small[lab_c]
            if flip_to_brown:
                brown = brown | sel
            else:
                brown = brown & ~sel

    sub = out[y0:y1, x0:x1]
    sub[pm] = C.CLASS_GREEN
    sub[brown & pm] = C.CLASS_BROWN
    return out


# ==========================================
# 6. MODEL
# ==========================================

def correct_prior(p, pi_sample, pi_true):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * (pi_true / (1 - pi_true)) / (pi_sample / (1 - pi_sample))
    return odds / (1 + odds)


def predict_prob(model, small, valid, pre=None):
    feats, guide, _ = pre if pre is not None else compute_features(small, valid)
    flat = feats.reshape(-1, feats.shape[-1])
    vi = np.flatnonzero(valid.ravel())
    p = np.zeros(valid.size, dtype=np.float32)
    unseen = np.zeros(valid.size, dtype=bool)
    if vi.size:
        x = flat[vi]
        raw = model["clf"].predict_proba(x)[:, 1]
        p[vi] = correct_prior(raw, model["prior_sample"], model["prior_true"])
        out = (x < model["feature_lo"]) | (x > model["feature_hi"])
        unseen[vi] = out.sum(axis=1) >= C.UNSEEN_FEATURES
    p = p.reshape(valid.shape)
    pr = np.clip(guided_filter(guide, p, C.GUIDED_RADIUS, C.GUIDED_EPS), 0, 1)
    pr[~valid] = 0
    return pr.astype(np.float32), guide, unseen.reshape(valid.shape)


def load_pair_small(img_path, mask_path):
    img, _ = read_image(img_path)
    gt = read_mask(mask_path)
    if img is None or gt is None or gt.shape != img.shape[:2]:
        return None
    small, _ = resize_to_work(img)
    gt_small = cv2.resize((gt > 0).astype(np.uint8), (small.shape[1], small.shape[0]),
                          interpolation=cv2.INTER_NEAREST) > 0
    return img, gt > 0, small, gt_small


def sample_image(item, seed):
    loaded = load_pair_small(item["path"], item["manual_mask"])
    if loaded is None:
        return None
    _, _, small, gt = loaded
    valid = valid_area(small)
    feats, _, names = compute_features(small, valid)
    rng = np.random.default_rng(seed)
    gt8 = gt.astype(np.uint8)
    near = cv2.dilate(gt8, _ellipse(2 * C.IGNORE_BAND + 1)) > 0
    ring = (cv2.dilate(gt8, _ellipse(C.HARD_RING)) > 0) & ~near
    thin = gt & ~(cv2.morphologyEx(gt8, cv2.MORPH_OPEN, _ellipse(C.THIN_OPEN)) > 0)

    def pick(idx, n):
        if idx.size == 0 or n <= 0:
            return np.zeros(0, dtype=np.int64)
        return rng.choice(idx, size=min(n, idx.size), replace=False)

    pos_all = np.flatnonzero((gt & valid).ravel())
    pos_thin = np.flatnonzero((thin & valid).ravel())
    neg_all = np.flatnonzero((valid & ~near).ravel())
    neg_ring = np.flatnonzero((valid & ring).ravel())
    n_thin = min(C.POS_PER_IMAGE // 4, pos_thin.size)
    pos = np.concatenate([pick(pos_thin, n_thin), pick(pos_all, C.POS_PER_IMAGE - n_thin)])
    neg = np.concatenate([pick(neg_all, C.NEG_PER_IMAGE // 2), pick(neg_ring, C.NEG_PER_IMAGE // 2)])
    flat = feats.reshape(-1, feats.shape[-1])
    x = np.concatenate([flat[pos], flat[neg]])
    y = np.concatenate([np.ones(pos.size, np.uint8), np.zeros(neg.size, np.uint8)])
    return x, y, (int((gt & valid).sum()), int((~gt & valid).sum())), names


def fit_model(samples):
    from sklearn.ensemble import HistGradientBoostingClassifier
    x = np.concatenate([s[0] for s in samples])
    y = np.concatenate([s[1] for s in samples])
    n_pos = sum(s[2][0] for s in samples)
    n_neg = sum(s[2][1] for s in samples)
    clf = HistGradientBoostingClassifier(**C.HGB)
    clf.fit(x, y)
    return {
        "version": "leaves_v3",
        "clf": clf,
        "feature_names": samples[0][3],
        "feature_lo": np.nanpercentile(x, 0.1, axis=0).astype(np.float32),
        "feature_hi": np.nanpercentile(x, 99.9, axis=0).astype(np.float32),
        "prior_sample": float(y.mean()),
        "prior_true": float(n_pos / max(n_pos + n_neg, 1)),
        "t_high": C.DEFAULT_HIGH,
        "t_low": C.DEFAULT_LOW,
        "hue_cut": C.HUE_CUT,
    }


def grid():
    return [(th, round(th - off, 2)) for th in C.GRID_HIGH for off in C.GRID_OFFSETS if th - off >= 0.15]


def iou(pred, gt):
    inter = np.count_nonzero(pred & gt)
    union = np.count_nonzero(pred | gt)
    return inter / union if union else float("nan")


def prf(pred, gt):
    tp = np.count_nonzero(pred & gt)
    fp = np.count_nonzero(pred & ~gt)
    fn = np.count_nonzero(~pred & gt)
    return tp, fp, fn


def exg_otsu(img_small, valid):
    """Baseline of the PixelCacao pipeline: excess green + Otsu."""
    rgb = img_small.astype(np.float32)
    tot = rgb.sum(-1) + 1.0
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / tot
    u8 = np.clip((exg + 1) * 127.5, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (u8 > t) & valid


# ==========================================
# 7. ANALYSIS OF ONE PHOTO
# ==========================================

def analyze(img, model, t_high=None, t_low=None, hue_cut=None):
    height, width = img.shape[:2]
    small, _ = resize_to_work(img)
    valid = valid_area(small)
    pr, guide, unseen = predict_prob(model, small, valid)
    t_high = model["t_high"] if t_high is None else t_high
    t_low = model["t_low"] if t_low is None else t_low
    m_small = clean_topology(hysteresis(pr, t_low, t_high))
    plant = upsample_mask(m_small, guide, width, height)
    plant &= cv2.resize(valid.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    labels = split_green_brown(img, plant, model.get("hue_cut") if hue_cut is None else hue_cut)

    n_plant = int(np.count_nonzero(labels))
    n_brown = int(np.count_nonzero(labels == C.CLASS_BROWN))
    uncertain = (pr > 0.3) & (pr < 0.7)
    return {
        "labels": labels,
        "prob_small": pr,
        "stats": {
            "pct_plant": round(100.0 * n_plant / labels.size, 3),
            "pct_green_in_plant": round(100.0 * (n_plant - n_brown) / max(n_plant, 1), 2),
            "pct_brown_in_plant": round(100.0 * n_brown / max(n_plant, 1), 2),
            "components": int(cv2.connectedComponents((labels > 0).astype(np.uint8), connectivity=8)[0] - 1),
            "uncertainty": round(float(uncertain[valid].mean()) if valid.any() else 0.0, 4),
            "out_of_training": round(float(unseen[m_small].mean()) if m_small.any() else 0.0, 3),
        },
    }


def review_reasons(stats):
    r = []
    if stats["pct_plant"] < 1.0:
        r.append("almost no plant")
    if stats["out_of_training"] > 0.15:
        r.append("colours not seen during training")
    if stats["uncertainty"] > 0.03:
        r.append("many uncertain pixels")
    if stats["pct_brown_in_plant"] > 40:
        r.append("a lot of brown: check the green/brown cut")
    return r


def panel(img, tiles_masks, out_path, width=640):
    h, w = img.shape[:2]
    s = width / float(w)
    small = cv2.resize(img, (width, int(h * s)), interpolation=cv2.INTER_AREA)
    tiles = [small]
    for m in tiles_masks:
        ms = cv2.resize(m.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        o = small.copy()
        for cls, rgb in C.CLASS_RGB.items():
            sel = ms == cls
            o[sel] = (0.45 * o[sel] + 0.55 * np.array(rgb)).astype(np.uint8)
        tiles.append(o)
    cv2.imwrite(out_path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ==========================================
# 8. COMMAND: TRAIN (+ per-plant cross-validation)
# ==========================================

def _sample_job(args):
    i, item = args
    try:
        cv2.setNumThreads(1)
        return item["file"], sample_image(item, i)
    except Exception:
        return item["file"], traceback.format_exc()


def _run_pool(fn, jobs, workers):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs))


def command_train(args):
    check_output(args.dataset, args.output)
    os.makedirs(args.output, exist_ok=True)
    items = [it for it in scan_dataset(args.dataset) if it["manual_mask"]]
    if not items:
        raise SystemExit("[!] There are no photos with a manual mask to train on.")
    plants = sorted({it["plant"] for it in items})
    print(f"[*] {len(items)} photos with a manual mask in {len(plants)} plants: {', '.join(plants)}")

    print("[*] Step 1/4: features and sampling...")
    t0 = time.time()
    samples = {}
    for name, out in _run_pool(_sample_job, list(enumerate(items)), args.jobs):
        if out is None:
            print(f"    [!] Skipping {name}: could not be read or the mask does not match.")
        elif isinstance(out, str):
            print(f"    [!] Error in {name}:\n{out}")
        else:
            samples[name] = out
    items = [it for it in items if it["file"] in samples]
    print(f"    {sum(len(s[1]) for s in samples.values()):,} pixels in {time.time() - t0:.0f} s")

    # ---- Leave-one-plant-out cross-validation ----
    eval_dir = os.path.join(args.output, "cv_evaluation")
    pdir = os.path.join(eval_dir, "panels")
    os.makedirs(pdir, exist_ok=True)
    print(f"[*] Step 2/4: leave-one-plant-out cross-validation ({len(plants)} folds)...")
    cv_preds = []   # (item, pr_small, guide, valid, gt_small, img, gt_full)
    for plant in plants:
        train = [samples[it["file"]] for it in items if it["plant"] != plant]
        test = [it for it in items if it["plant"] == plant]
        if not train or not test:
            continue
        m = fit_model(train)
        for it in test:
            img, gt_full, small, gt_small = load_pair_small(it["path"], it["manual_mask"])
            valid = valid_area(small)
            pr, guide, _ = predict_prob(m, small, valid)
            cv_preds.append((it, m, pr, guide, valid, gt_small, img, gt_full, small))
        print(f"    fold {plant}: trained with {len(train)} photos, evaluated on {len(test)}")

    print("[*] Step 3/4: calibrating thresholds (IoU at the analysis scale)...")
    best, best_score = None, -1
    print("    t_high  t_low    IoU")
    for th, tl in grid():
        tp = fp = fn = 0
        for _, _, pr, _, _, gt, *_ in cv_preds:
            a, b, c = prf(clean_topology(hysteresis(pr, tl, th)), gt)
            tp, fp, fn = tp + a, fp + b, fn + c
        score = tp / max(tp + fp + fn, 1)
        print(f"    {th:5.2f}   {tl:5.2f}   {score:.4f}")
        if score > best_score:
            best, best_score = (th, tl), score
    print(f"    -> thresholds high {best[0]:.2f}, low {best[1]:.2f} (IoU {best_score:.4f})")

    # Full-resolution evaluation with the chosen thresholds
    rows = []
    tot = {"v3": [0, 0, 0], "exg_otsu": [0, 0, 0]}
    for it, m, pr, guide, valid, gt_small, img, gt_full, small in cv_preds:
        h, w = gt_full.shape
        plant = upsample_mask(clean_topology(hysteresis(pr, best[1], best[0])), guide, w, h)
        plant &= cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        base = cv2.resize(exg_otsu(small, valid).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        labels = split_green_brown(img, plant)
        for k, pred in (("v3", plant), ("exg_otsu", base)):
            for j, v in enumerate(prf(pred, gt_full)):
                tot[k][j] += v
        tp, fp, fn = prf(plant, gt_full)
        n_pl = max(int(np.count_nonzero(labels)), 1)
        rows.append({"plant": it["plant"], "file": it["file"],
                     "iou_v3": round(iou(plant, gt_full), 4),
                     "precision_v3": round(tp / max(tp + fp, 1), 4),
                     "recall_v3": round(tp / max(tp + fn, 1), 4),
                     "iou_exg_otsu": round(iou(base, gt_full), 4),
                     "pct_brown_in_plant": round(100.0 * np.count_nonzero(labels == 2) / n_pl, 2)})
        manual = gt_full.astype(np.uint8)  # class 1 on the whole manual mask
        panel(img, [manual, labels],
              os.path.join(pdir, f"{it['plant']}_{os.path.splitext(it['file'])[0]}_photo_manual_auto.jpg"))
        print(f"    {it['plant']} {it['file']}: IoU v3 {rows[-1]['iou_v3']:.3f} | "
              f"ExG+Otsu {rows[-1]['iou_exg_otsu']:.3f} | brown {rows[-1]['pct_brown_in_plant']:.1f}%")

    def summ(t):
        tp, fp, fn = t
        return {"iou": tp / max(tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}

    summary = {k: summ(v) for k, v in tot.items()}
    print(f"\n=== Development calibration, pooled thresholds ({len(rows)} photos, full resolution) ===")
    for k, s in summary.items():
        print(f"    {k:9s} IoU {s['iou']:.3f} | precision {s['precision']:.3f} | recall {s['recall']:.3f}")
    with open(os.path.join(eval_dir, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(eval_dir, "summary.json"), "w") as f:
        json.dump({"protocol": "development_pooled_calibration",
                   "thresholds": {"t_high": best[0], "t_low": best[1]}, "methods": summary,
                   "photos": len(rows), "note": "plant/background; the manual masks have no class 2, "
                                                "so green/brown cannot be measured against them"},
                  f, indent=2)

    print("[*] Step 4/4: final model with all the photos...")
    model = fit_model(list(samples.values()))
    model["t_high"], model["t_low"] = best
    model["train_images"] = [it["file"] for it in items]
    model["cv"] = summary
    model["date"] = time.strftime("%Y-%m-%d %H:%M")
    import joblib
    path = os.path.join(args.output, C.MODEL_FILENAME)
    joblib.dump(model, path, compress=3)
    print(f"[OK] Model: {path}")
    print(f"[OK] Evaluation: {eval_dir}")


# ==========================================
# 9. COMMAND: LABEL
# ==========================================

def command_label(args):
    import joblib
    check_output(args.dataset, args.output)
    model_path = args.model or os.path.join(args.output, C.MODEL_FILENAME)
    if not os.path.exists(model_path):
        raise SystemExit(f"[!] {model_path} does not exist: run 'train' first.")
    model = joblib.load(model_path)
    if args.hue_cut is not None:
        model["hue_cut"] = args.hue_cut
    print(f"[*] Model {model_path} | thresholds {model['t_high']:.2f}/{model['t_low']:.2f} | "
          f"green/brown cut {model['hue_cut']:.0f} degrees")

    items = scan_dataset(args.dataset)
    todo = [it for it in items if not it["manual_mask"]]
    print(f"[*] {len(items)} photos; {len(items) - len(todo)} with a manual mask (left untouched); "
          f"{len(todo)} to label")
    if args.limit:
        todo = todo[:args.limit]

    report_path = os.path.join(args.output, C.REPORT_FILENAME)
    fields = ["plant", "visit", "file", "pct_plant", "pct_green_in_plant",
              "pct_brown_in_plant", "components", "uncertainty",
              "out_of_training", "review", "reason", "seconds"]
    pdir = os.path.join(args.output, "panels")
    os.makedirs(pdir, exist_ok=True)
    flagged = []
    with open(report_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for k, it in enumerate(todo):
            t0 = time.time()
            masks_dir = os.path.join(args.output, it["plant"], "dataset", "masks")
            over_dir = os.path.join(args.output, it["plant"], "dataset", "overlays")
            os.makedirs(masks_dir, exist_ok=True)
            os.makedirs(over_dir, exist_ok=True)
            mpath = os.path.join(masks_dir, mask_filename(it["file"]))
            if os.path.exists(mpath) and not args.overwrite:
                print(f"[-] Already exists in the output (use --overwrite): {mpath}")
                continue
            try:
                img, profile = read_image(it["path"])
                if img is None:
                    print(f"[!] Could not read {it['path']}")
                    continue
                res = analyze(img, model)
                save_mask(res["labels"], mpath, profile)
                save_overlay(img, res["labels"], os.path.join(over_dir, overlay_filename(it["file"])))
                panel(img, [res["labels"]], os.path.join(
                    pdir, f"{it['plant']}_{os.path.splitext(it['file'])[0]}_photo_auto.jpg"))
                st = res["stats"]
                reasons = review_reasons(st)
                if reasons:
                    flagged.append(f"{it['plant']}/{it['file']}")
                el = time.time() - t0
                writer.writerow({"plant": it["plant"], "visit": it["visit"], "file": it["file"],
                                 **st, "review": "yes" if reasons else "no",
                                 "reason": "; ".join(reasons), "seconds": round(el, 1)})
                fh.flush()
                print(f"[+] {k + 1}/{len(todo)} {it['plant']}/{it['visit']}/{it['file']}: "
                      f"plant {st['pct_plant']:.1f}% | green {st['pct_green_in_plant']:.1f}% | "
                      f"brown {st['pct_brown_in_plant']:.1f}% | "
                      f"{'REVIEW: ' + ', '.join(reasons) if reasons else 'ok'} | {el:.1f}s")
            except Exception as e:
                print(f"[!!!] Error in {it['file']}: {e}")
                traceback.print_exc()

    print(f"\n[OK] Masks in {args.output}\\<plant>\\dataset\\masks | report {report_path}")
    if flagged:
        print(f"    Review first ({len(flagged)}): {', '.join(flagged)}")


# ==========================================
# 10. ENTRY POINT
# ==========================================

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Automatic labelling of cacao leaves (green / brown)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train with the manual masks and evaluate per plant")
    p.add_argument("--dataset", default=os.path.join(here, "plant_dataset"))
    p.add_argument("--output", default=os.path.join(here, "outputs", "leaf_autolabel_v3"))
    p.add_argument("--jobs", type=int, default=C.WORKERS)

    p = sub.add_parser("label", help="Generate 0/1/2 masks for the photos without a manual mask")
    p.add_argument("--dataset", default=os.path.join(here, "plant_dataset"))
    p.add_argument("--output", default=os.path.join(here, "outputs", "leaf_autolabel_v3"))
    p.add_argument("--model", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--hue-cut", dest="hue_cut", type=float, default=None,
                   help=f"Lab hue (degrees) below which the leaf is brown (default {C.HUE_CUT:.0f})")
    p.add_argument("--overwrite", action="store_true", help="Rewrite masks in the OUTPUT folder")

    args = parser.parse_args()
    {"train": command_train, "label": command_label}[args.command](args)


if __name__ == "__main__":
    main()
