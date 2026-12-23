"""
3-class auto-labelling of cacao seedlings (0 background, 1 green, 2 brown,
3 yellow) - HSV HistGradientBoosting colour classifier, VERSION 2.

Pipeline
  1. Plant contour: leaf_autolabel_v3 (HistGradientBoosting plant/background,
     coarse mask) refined by a fine-tuned SAM 2.1 Hiera B+ (leaf_autolabel_sam).
  2. Colour: per-pixel HistGradientBoosting classifier on HSV + Lab +
     normalised RGB of the smoothed plant crop, trained with the annotator's
     corrected 3-class masks.
  3. Small lesions: brown spots surrounded by green are rescued after the
     cleaning step (see b) below).

Folder layout (everything relative to this file; only code is versioned):
  plant_dataset/<plant>/visit_<date>/<photo>.JPG          photos (only read)
  masks_3class/<plant>/dataset/annotators/<NAME>/masks/   corrected masks (only read)
  models/   leaf_model_v3.joblib, sam2_leaves_tuned.pt,
            hsv_hgb_v2_color_classifier.joblib, sam2.1_hiera_base_plus.pt
  outputs/  everything this script writes

What version 2 fixes
  1) Pale dry leaves (cream/beige) -> yellow, and dark damaged leaves/spots ->
     yellow or green. The corrected masks started from the 22/35 hue rule
     (brown < 22 <= yellow < 35 at any brightness), so cream dry tissue
     (H~32, Lab chroma~27) and dark olive (H~24, L~55-90) stayed "yellow".
     Hue cannot tell a vivid yellow from a dull one; the Lab CHROMA can: real
     chlorosis has chroma ~52 and dry tissue ~20-37, and at L < 80 every
     "yellow" pixel has chroma < 40 (a dark yellow looks olive/brown).
  2) Small brown spots -> green: the classifier detected them (brown core with
     a yellow halo), but the cleaning (probabilities smoothed with sigma 2 +
     specks < 400 px touching another class -> neighbour) erased them all.

How
  a) Refined training labels (in memory only; the annotator's files are never
     modified): inside what the annotator marked yellow, Lab chroma < C_VIVID
     (40) -> brown ("dull yellow" = pale or dark dry tissue).
  b) Lesion rescue: on the UNSMOOTHED prediction, every non-green spot of
     LES_MIN..LES_MAX px surrounded by green (3 px ring: >= 60 % green,
     <= 30 % background) with a brown core (>= 20 %), >= 3 px from the contour
     border, redder than its ring (a* + 6) and not bluish is marked brown as a
     whole (core + halo) after the cleaning. The filters come from a visual
     review of the marked spots: without them half were leaf borders against
     the tarp/pot, veins or shadows; with them ~85 % are real lesions.
     Attenuated prior correction (exponent 0.7): with the refined labels
     yellow is only ~1.7 % of the pixels and the full prior sent too much
     vivid chlorosis to green.
  c) Learned HSV indices (H, S, V, Lab L and chroma percentiles per class).
  d) Leave-one-plant-out (LOPO) evaluation against BOTH targets (original and
     refined labels) of: a baseline trained with the original labels, v2
     without lesion rescue, v2 with lesion rescue (the model used) and the
     22/35 hue-rule reference. It also measures the three problems: % of dull
     pale and dark pixels that come out brown, % of vivid chlorosis that stays
     yellow and the recall of small lesions.

Commands
  train   contour (reuses models/ unless --retrain) + colour classifier + LOPO
          + learned HSV indices
  label   all the photos (corrected ones are copied unchanged) + overlays +
          panels + metrics_summary.csv + composition_per_visit.png +
          annotator_suggestions/ (corrections with rule a) applied, only for
          the annotator to review)
  all     train + label

Usage (from this folder):
  python autolabel_color_hsv_v2.py all
  python autolabel_color_hsv_v2.py train [--retrain]
  python autolabel_color_hsv_v2.py label
"""

import os
import sys
sys.dont_write_bytecode = True
import csv
import json
import time
import glob
import shutil
import argparse

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import leaf_autolabel_v3 as h  # noqa: E402
import color_utils as cu       # noqa: E402

DATASET = os.path.join(HERE, "plant_dataset")
ANNOTATIONS = os.path.join(HERE, "masks_3class")
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "outputs")
COLOR_MODEL_FILENAME = "hsv_hgb_v2_color_classifier.joblib"

GREEN, BROWN, YELLOW = cu.GREEN, cu.BROWN, cu.YELLOW
CLS = (GREEN, BROWN, YELLOW)
NAMES = {GREEN: "green", BROWN: "brown", YELLOW: "yellow"}
FEATURES = ("H", "S", "V", "L", "a", "b", "r_norm", "g_norm", "b_norm")


class K:
    ANNOTATOR = "Gissel"
    SAMPLE_PER_CLASS = 15000      # pixels per class and per photo (balanced)
    SEED = 0
    SMOOTH_SIGMA = 2.0            # probability smoothing (cleaning of large areas)
    CHUNK = 1_000_000             # pixels per block when predicting
    HGB = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40,
               l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
               n_iter_no_change=20, random_state=0)
    PERCENTILES = (5, 25, 50, 75, 95)
    # a) vivid vs dull yellow (OpenCV Lab chroma, ~CIE C*)
    C_VIVID = 40.0                # real chlorosis ~52 | cream/olive dry tissue ~20-37
    # b) small lesions on green leaf
    LES_MIN = 20                  # px; fewer = noise
    LES_MAX = 3000                # px (~60 px diameter at 5280 px width)
    LES_RING = 3                  # px of the ring around the spot
    LES_RING_GREEN = 0.6          # minimum fraction of green in the ring
    LES_RING_BACKGROUND = 0.3     # maximum fraction of background in the ring (not on the plant border)
    LES_CORE = 0.2                # the spot must have >= 20 % brown pixels in the raw prediction
    LES_EDGE = 3                  # px: no pixel of the spot closer than 3 px to the contour border
    LES_DA = 6.0                  # mean a* (reddish) of the spot >= a* of its ring + 6
    LES_RING_COLOR = 3            # px of the ring used to compare the colour
    LES_HIT = 0.3                 # a real lesion counts as detected if >= 30 % comes out brown
    PRIOR_EXP = 0.7               # attenuated prior correction (1 = full); 0.7 keeps more vivid chlorosis
    # colour groups to measure the problems (without labels)
    WARM_H = (22, 35)             # band the 22/35 rule called "yellow"
    PALE_L = 140                  # pale: L >= 140 and chroma < C_VIVID
    DARK_L = (20, 90)             # dark: 20 <= L < 90 and chroma < C_VIVID
    VIVID_L = 100                 # vivid chlorosis: L >= 100 and chroma >= C_VIVID


# variants evaluated in LOPO: (name, training labels, lesion rescue, prior exponent)
CONFIGS = [("baseline_original_labels", "original", False, 1.0),
           ("v2_refined_no_lesions", "refined", False, K.PRIOR_EXP),
           ("v2_refined_with_lesions", "refined", True, K.PRIOR_EXP)]
REF_NAME = "reference_hue_rules_22_35"
TARGETS = ("original", "refined")


class P:
    """Paths in use (defaults above; overridable from the command line)."""
    dataset = DATASET
    annotations = ANNOTATIONS
    models = MODELS
    out = OUT

    @classmethod
    def color_model(cls):
        return os.path.join(cls.models, COLOR_MODEL_FILENAME)


# ==========================================
# DATA
# ==========================================

def corrections(annotator):
    """{mask_file: path} of the annotator's corrected masks."""
    out = {}
    pattern = os.path.join(P.annotations, "plant_*", "dataset", "annotators", annotator, "masks", "*_mask.tif")
    for p in sorted(glob.glob(pattern)):
        if os.path.basename(p) in out:
            raise ValueError(f"Duplicate correction filename: {os.path.basename(p)}")
        out[os.path.basename(p)] = p
    return out


def plant_of(mask_path):
    return os.path.relpath(mask_path, P.annotations).split(os.sep)[0]


def all_photos():
    """(plant, visit, photo, photo path) of every photo of the dataset."""
    out = []
    for ip in sorted(glob.glob(os.path.join(P.dataset, "plant_*", "visit_*", "*.JPG"))):
        out.append((os.path.basename(os.path.dirname(os.path.dirname(ip))),
                    os.path.basename(os.path.dirname(ip)), os.path.basename(ip), ip))
    return out


def mask_name(fname):
    return os.path.splitext(fname)[0] + "_mask.tif"


def photo_of(plant, mname):
    found = glob.glob(os.path.join(P.dataset, plant, "visit_*", mname.replace("_mask.tif", ".JPG")))
    if not found:
        raise SystemExit(f"[!] No photo for {mname} in {os.path.join(P.dataset, plant)}")
    return found[0]


# ==========================================
# COLOUR: FEATURES, RULES AND GROUPS
# ==========================================

def features(crop, sel):
    """(N, 9) float32 of the sel pixels of the smoothed RGB crop."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[sel].astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)[sel].astype(np.float32)
    rgb = crop[sel].astype(np.float32)
    rgbn = rgb / np.maximum(rgb.sum(1, keepdims=True), 1.0)
    return np.hstack([hsv, lab, rgbn])


def refine_targets(gt, col):
    """a) Annotator's yellow with chroma < C_VIVID -> brown (pale or dark dry tissue)."""
    out = gt.copy()
    out[col["pm"] & (gt == YELLOW) & (col["chroma"] < K.C_VIVID)] = BROWN
    return out


def color_groups(col):
    """Pixels where the problems show up, defined by colour only (they work on unlabelled photos)."""
    H, L, C, pm = col["H"], col["L"], col["chroma"], col["pm"]
    warm = pm & (H >= K.WARM_H[0]) & (H < K.WARM_H[1])
    return {"pale": warm & (L >= K.PALE_L) & (C < K.C_VIVID),
            "dark": warm & (L >= K.DARK_L[0]) & (L < K.DARK_L[1]) & (C < K.C_VIVID),
            "vivid_chlorosis": warm & (L >= K.VIVID_L) & (C >= K.C_VIVID)}


GROUP_EXPECTED = {"pale": BROWN, "dark": BROWN, "vivid_chlorosis": YELLOW}


def find_lesions(lab, pm):
    """b) Non-green spots of LES_MIN..LES_MAX px surrounded by green -> bool mask."""
    nonv = (pm & (lab > 0) & (lab != GREEN)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(nonv, connectivity=8)
    out = np.zeros(pm.shape, bool)
    if n <= 1:
        return out
    area = st[:, cv2.CC_STAT_AREA]
    cand = (area >= K.LES_MIN) & (area <= K.LES_MAX)
    cand[0] = False
    if not cand.any():
        return out
    lab_c = np.where(cand[cc], cc, 0).astype(np.float32)
    k = np.ones((2 * K.LES_RING + 1, 2 * K.LES_RING + 1), np.uint8)
    dil = cv2.dilate(lab_c, k)
    ring = (dil > 0) & (lab_c == 0) & ~(nonv.astype(bool) & ~cand[cc])
    ring_other = (dil > 0) & (nonv.astype(bool) & ~cand[cc])     # touching another large non-green area
    ids = dil[ring].astype(np.int64)
    tot = np.bincount(ids, minlength=n) + np.bincount(dil[ring_other].astype(np.int64), minlength=n)
    green = np.bincount(ids, weights=(lab[ring] == GREEN).astype(np.float64), minlength=n)
    bg = np.bincount(ids, weights=(~pm[ring]).astype(np.float64), minlength=n)
    ok = (cand & (green >= K.LES_RING_GREEN * np.maximum(tot, 1))
          & (bg <= K.LES_RING_BACKGROUND * np.maximum(tot, 1)))
    ok[0] = False
    return ok[cc]


def lesion_mask(raw, pm, crop):
    """
    b) Lesions to mark brown: find_lesions spots on the raw prediction that
    also (visual review of the candidate spots):
      - have a brown core (>= LES_CORE): a yellow-only speck is not necrosis
      - do not touch the contour border (>= LES_EDGE px): there the smoothing mixes the
        leaf with the blue tarp or the grey pot and false spots appear
      - are redder than their green ring (a* >= ring + LES_DA): a brown, cream or
        whitish lesion raises a*; a shadow, vein or reflection does not
      - are not bluish (mean b* >= 0): holes through which the tarp is seen
    """
    les = find_lesions(raw, pm)
    n, cc = cv2.connectedComponents(les.astype(np.uint8), connectivity=8)
    if n <= 1:
        return les
    idx = cc.ravel()
    tot = np.maximum(np.bincount(idx, minlength=n), 1)
    brown = np.bincount(idx, weights=(raw == BROWN).ravel().astype(np.float64), minlength=n)
    dist = cv2.distanceTransform(pm.astype(np.uint8), cv2.DIST_L2, 5)
    dmin = np.full(n, np.inf)
    np.minimum.at(dmin, idx, dist.ravel())
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    A = lab[..., 1].astype(np.float64) - 128.0
    B = lab[..., 2].astype(np.float64) - 128.0
    a_in = np.bincount(idx, weights=A.ravel(), minlength=n) / tot
    b_in = np.bincount(idx, weights=B.ravel(), minlength=n) / tot
    k = np.ones((2 * K.LES_RING_COLOR + 1, 2 * K.LES_RING_COLOR + 1), np.uint8)
    dil = cv2.dilate(cc.astype(np.float32), k)
    ring = (dil > 0) & (cc == 0) & pm
    rid = dil[ring].astype(np.int64)
    a_ring = np.bincount(rid, weights=A[ring], minlength=n) / np.maximum(np.bincount(rid, minlength=n), 1)
    ok = (brown >= K.LES_CORE * tot) & (dmin >= K.LES_EDGE) & (a_in - a_ring >= K.LES_DA) & (b_in >= 0)
    ok[0] = False
    return ok[cc]


def gt_lesion_mask(gt, pm):
    """Small lesions of the ground truth: non-green spots surrounded by green with >= LES_CORE brown."""
    les = find_lesions(gt, pm)
    n, cc = cv2.connectedComponents(les.astype(np.uint8), connectivity=8)
    if n <= 1:
        return les
    tot = np.maximum(np.bincount(cc.ravel(), minlength=n), 1)
    brown = np.bincount(cc.ravel(), weights=(gt == BROWN).ravel().astype(np.float64), minlength=n)
    ok = brown >= K.LES_CORE * tot
    ok[0] = False
    return ok[cc]


# ==========================================
# PREDICTION
# ==========================================

def class_counts(y):
    return np.array([np.count_nonzero(y == c) for c in CLS], np.int64)


def prior_weights(pixel_counts, sample_counts):
    pi = pixel_counts / max(pixel_counts.sum(), 1)
    s = sample_counts / max(sample_counts.sum(), 1)
    return (pi / np.maximum(s, 1e-12)).astype(np.float32)


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(**K.HGB)
    clf.fit(X, y)
    return clf


def predict_proba(clf, crop, pm):
    """Probabilities (h, w, 3) in CLS order; 0 outside pm."""
    X = features(crop, pm)
    prob_px = np.empty((len(X), len(CLS)), np.float32)
    for i in range(0, len(X), K.CHUNK):
        prob_px[i:i + K.CHUNK] = clf.predict_proba(X[i:i + K.CHUNK])
    order = [list(clf.classes_).index(c) for c in CLS]
    prob = np.zeros(pm.shape + (len(CLS),), np.float32)
    prob[pm] = prob_px[:, order]
    return prob


def to_labels(prob, pm, weights, lesions, crop=None, prior_exp=K.PRIOR_EXP):
    """
    (attenuated) prior -> raw label (unsmoothed) -> cleaning of large areas
    (sigma 2 + specks < 400 px to the neighbour) -> if lesions, the lesions of the raw
    label (lesion_mask) come back as brown. Returns (labels, n_lesions).
    """
    p = prob * (weights ** prior_exp)
    p /= np.maximum(p.sum(-1, keepdims=True), 1e-12)
    cls = np.array(CLS, np.uint8)
    raw = cls[np.argmax(p, axis=-1)]
    raw[~pm] = 0
    ps = np.dstack([cv2.GaussianBlur(p[..., i], (0, 0), K.SMOOTH_SIGMA) for i in range(p.shape[-1])])
    lab = cls[np.argmax(ps, axis=-1)]
    lab[~pm] = 0
    lab = cu.finish(pm, lab)
    n = 0
    if lesions:
        les = lesion_mask(raw, pm, crop)
        lab[les] = BROWN
        n = cv2.connectedComponents(les.astype(np.uint8), connectivity=8)[0] - 1
    return lab, n


def predict_labels(bundle, crop, pm):
    prob = predict_proba(bundle["model"], crop, pm)
    return to_labels(prob, pm, np.array(bundle["prior_weights"], np.float32), bundle["lesions"], crop,
                     bundle["prior_exp"])


# ==========================================
# METRICS
# ==========================================

def confusion(pred, gt, pm):
    idx = gt[pm].astype(np.int64) * 4 + pred[pm].astype(np.int64)
    return np.bincount(idx, minlength=16).reshape(4, 4)


def scores(cm):
    iou = {}
    for c in CLS:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        iou[NAMES[c]] = 100.0 * tp / max(tp + fp + fn, 1)
    acc = 100.0 * sum(cm[c, c] for c in CLS) / max(cm[1:, :].sum(), 1)
    return {"mean_iou": float(np.mean(list(iou.values()))), "accuracy": float(acc),
            **{f"iou_{k}": float(v) for k, v in iou.items()}}


def group_stats(pred, groups):
    """{group: [pixels with the expected class, pixels of the group]}"""
    return {g: np.array([np.count_nonzero(pred[s] == GROUP_EXPECTED[g]), int(s.sum())], np.int64)
            for g, s in groups.items()}


def lesion_hits(pred, gt_les):
    """[real lesions detected, real lesions] (>= LES_HIT of the spot comes out brown)."""
    n, cc = cv2.connectedComponents(gt_les.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.array([0, 0], np.int64)
    tot = np.bincount(cc.ravel(), minlength=n)
    hit = np.bincount(cc.ravel(), weights=(pred == BROWN).ravel().astype(np.float64), minlength=n)
    return np.array([int(np.sum(hit[1:] >= K.LES_HIT * tot[1:])), n - 1], np.int64)


def pct(a):
    return round(100.0 * a[0] / max(a[1], 1), 2)


# ==========================================
# 1. CONTOUR (v3 + SAM 2.1)
# ==========================================

def ensure_contour(a):
    import leaf_autolabel_sam as sam
    files = (h.C.MODEL_FILENAME, sam.S.MODEL_FILENAME)
    os.makedirs(P.models, exist_ok=True)
    if not a.retrain:
        missing = [f for f in files if not os.path.exists(os.path.join(P.models, f))]
        if not missing:
            print(f"[*] Contour: v3 + SAM models already present in {P.models} (use --retrain to repeat)")
            return
        print(f"[*] Contour: missing {', '.join(missing)} in {P.models}; training v3 + SAM")
    train_contour(a)


def train_contour(a):
    """Retrain v3 + SAM with the corrected masks turned into 0/1 contours."""
    import leaf_autolabel_sam as sam
    corr = corrections(a.annotator)
    if not corr:
        raise SystemExit(f"[!] There are no corrections by {a.annotator} in {P.annotations}")
    cdir = os.path.join(P.out, "training_contours")
    paths = {}
    for name, p in corr.items():
        plant = plant_of(p)
        d = os.path.join(cdir, plant)
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, name)
        m = cu.read_mask(p)
        _, profile = cu.read_image(photo_of(plant, name))
        cu.save_mask((m > 0).astype(np.uint8), out, profile)        # 3 classes -> 0/1 contour
        paths[name] = out
    print(f"[*] Contour: {len(paths)} corrections by {a.annotator} -> 0/1 contours in {cdir}; retraining v3 + SAM")

    original_scan = h.scan_dataset

    def labeled_scan(root):
        items = original_scan(root)
        for it in items:
            it["manual_mask"] = paths.get(mask_name(it["file"]))   # only the corrected ones
        return items

    h.scan_dataset = labeled_scan
    try:
        sam.command_train(argparse.Namespace(dataset=P.dataset, output=P.models, steps=a.steps, jobs=a.jobs))
    finally:
        h.scan_dataset = original_scan


# ==========================================
# 2. COLOUR CLASSIFIER
# ==========================================

def load_records(annotator):
    """Per corrected photo: balanced samples (original and refined labels), counts,
    per-class histograms, colour groups, real lesions and the 22/35 rule."""
    rng = np.random.default_rng(K.SEED)
    recs = []
    for name, p in corrections(annotator).items():
        t0 = time.time()
        plant = plant_of(p)
        ip = photo_of(plant, name)
        img, _ = cu.read_image(ip)
        g = cu.read_mask(p)
        col = cu.plant_color(img, g > 0)
        y0, y1, x0, x1 = col["box"]
        pm = col["pm"].copy()
        crop = col["crop"].copy()
        gts = {"original": g[y0:y1, x0:x1].copy()}
        gts["refined"] = refine_targets(gts["original"], col)
        X = features(crop, pm)
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[pm]
        chan = np.hstack([hsv, col["L"][pm][:, None].astype(np.uint8),
                          np.clip(col["chroma"][pm], 0, 255)[:, None].astype(np.uint8)])   # H S V L chroma
        rec = dict(plant=plant, visit=os.path.basename(os.path.dirname(ip)), name=name, crop=crop, pm=pm, gt=gts,
                   groups=color_groups(col), gt_les=gt_lesion_mask(gts["refined"], pm), X={}, y={}, counts={}, hist={})
        for t, gt in gts.items():
            y = gt[pm]
            idx = []
            for c in CLS:
                ic = np.flatnonzero(y == c)
                if ic.size:
                    idx.append(rng.choice(ic, min(ic.size, K.SAMPLE_PER_CLASS), replace=False))
            idx = np.concatenate(idx)
            rec["X"][t], rec["y"][t], rec["counts"][t] = X[idx], y[idx], class_counts(y)
            hist = np.zeros((len(CLS), chan.shape[1], 256), np.int64)
            for i, c in enumerate(CLS):
                sel = y == c
                for ch in range(chan.shape[1]):
                    hist[i, ch] = np.bincount(chan[sel, ch], minlength=256)
            rec["hist"][t] = hist
        rec["ref"] = cu.classify_hue_ranges(col)                     # reference rule (22/35)
        recs.append(rec)
        del img, col, X
        c0, c1 = rec["counts"]["original"], rec["counts"]["refined"]
        print(f"    {plant} {rec['visit'][6:]}: {pm.sum():>9,d} px | yellow original {c0[2]:>8,d} -> refined "
              f"{c1[2]:>8,d} ({c0[2] - c1[2]:,d} move to brown) | real lesions "
              f"{lesion_hits(rec['gt']['refined'], rec['gt_les'])[1]:3d} | {time.time() - t0:.1f} s", flush=True)
    return recs


def train_set(recs, target):
    X = np.concatenate([r["X"][target] for r in recs])
    y = np.concatenate([r["y"][target] for r in recs])
    counts = np.sum([r["counts"][target] for r in recs], axis=0)
    return X, y, prior_weights(counts, class_counts(y))


def hsv_indices(recs, annotator):
    def stats(hist):
        n = hist.sum()
        cum = np.cumsum(hist)
        d = {f"p{q}": int(np.searchsorted(cum, q / 100.0 * n)) for q in K.PERCENTILES}
        d["mean"] = round(float((hist * np.arange(256)).sum() / max(n, 1)), 2)
        return d

    def table(target):
        tot = np.sum([r["hist"][target] for r in recs], axis=0)
        return {NAMES[c]: {"pixels": int(tot[i, 0].sum()),
                           **{ch: stats(tot[i, k]) for k, ch in enumerate(("H", "S", "V", "L", "chroma_Lab"))}}
                for i, c in enumerate(CLS)}

    out = {
        "description": "Statistics of the real pixels of each class in the corrected masks (only inside "
                       "the contour). OpenCV scale: H 0-179 (degrees/2), S, V and L 0-255, Lab chroma = hypot(a-128, "
                       "b-128) (~CIE C*). Computed on the smoothed crop (sigma 1.5), like the classifier "
                       "features.",
        "annotator": annotator,
        "photos": len(recs),
        "plants": sorted({r["plant"] for r in recs}),
        "v2_criterion": {"yellow": f"vivid chlorosis: yellow hue and Lab chroma >= {K.C_VIVID:g}",
                         "brown": f"necrosis/dry tissue: brown hue, or yellow hue with Lab chroma < {K.C_VIVID:g} "
                                  "(pale cream/beige or dark olive), or a small spot on a green leaf",
                         "green": "green tissue"},
        "hue_rules_22_35": {"brown": "5 <= H < 22", "yellow": "22 <= H < 35", "green": "35 <= H <= 95",
                            "S_min": cu.C.S_MIN, "V_min": cu.C.V_MIN},
        "classes": table("refined"),
        "classes_original_labels": table("original"),
    }
    with open(os.path.join(P.out, "learned_hsv_indices.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for title, key in (("refined (v2, used for training)", "classes"), ("original", "classes_original_labels")):
        print(f"\n=== Learned indices, {title} labels: p5 / p25 / p50 / p75 / p95 | mean ===")
        for name, d in out[key].items():
            print(f"    {name:9s} " + "  ".join(
                f"{ch[0] if ch != 'chroma_Lab' else 'C'} {d[ch]['p5']:3d}/{d[ch]['p25']:3d}/{d[ch]['p50']:3d}/"
                f"{d[ch]['p75']:3d}/{d[ch]['p95']:3d}|{d[ch]['mean']:5.1f}"
                for ch in ("H", "S", "V", "L", "chroma_Lab")))
    return out


def new_acc():
    return {"cm": {t: np.zeros((4, 4), np.int64) for t in TARGETS},
            "grp": {g: np.zeros(2, np.int64) for g in GROUP_EXPECTED}, "les": np.zeros(2, np.int64),
            "spots": np.zeros(2, np.int64)}


def spots_without_gt(pred, r):
    """[small brown spots in the prediction, of them with nothing non-green in the ground truth].
    Many of the "without GT" ones are real lesions the ground truth lacks (the original cleaning
    erased them before the annotator corrected the masks)."""
    sp = find_lesions(pred, r["pm"]) & (pred == BROWN)
    n, cc = cv2.connectedComponents(sp.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.array([0, 0], np.int64)
    gt = r["gt"]["refined"]
    tot = np.bincount(cc.ravel(), minlength=n)
    ov = np.bincount(cc.ravel(), weights=((gt > 0) & (gt != GREEN)).ravel().astype(np.float64), minlength=n)
    return np.array([n - 1, int(np.sum(ov[1:] < 0.1 * tot[1:]))], np.int64)


def add_eval(acc, pred, r):
    for t in TARGETS:
        acc["cm"][t] += confusion(pred, r["gt"][t], r["pm"])
    for g, v in group_stats(pred, r["groups"]).items():
        acc["grp"][g] += v
    acc["les"] += lesion_hits(pred, r["gt_les"])
    acc["spots"] += spots_without_gt(pred, r)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def train_color(a):
    t0 = time.time()
    print(f"[*] Colour: reading the corrections of {a.annotator} ...")
    recs = load_records(a.annotator)
    if not recs:
        raise SystemExit(f"[!] There are no corrections by {a.annotator} in {P.annotations}")
    plants = sorted({r["plant"] for r in recs})
    print(f"[*] {len(recs)} corrected photos ({', '.join(plants)}) in {time.time() - t0:.0f} s")
    hsv_indices(recs, a.annotator)

    methods = [c[0] for c in CONFIGS] + [REF_NAME]
    accs = {p: {m: new_acc() for m in methods} for p in plants}
    img_rows = []
    print("\n=== Leave-one-plant-out cross-validation (LOPO) ===")
    for p in plants:
        t1 = time.time()
        test = [r for r in recs if r["plant"] == p]
        models = {}
        for target in TARGETS:
            X, y, w = train_set([r for r in recs if r["plant"] != p], target)
            models[target] = (fit(X, y), w)
        for r in test:
            row = {"plant": p, "visit": r["visit"], "file": r["name"].replace("_mask.tif", ".JPG")}
            probs = {t: predict_proba(models[t][0], r["crop"], r["pm"]) for t in models}
            for m, target, les, pexp in CONFIGS:
                pred, _ = to_labels(probs[target], r["pm"], models[target][1], les, r["crop"], pexp)
                add_eval(accs[p][m], pred, r)
                for t in TARGETS:
                    row[f"mean_iou_{m}_vs_{t}"] = round(scores(confusion(pred, r["gt"][t], r["pm"]))["mean_iou"], 2)
            add_eval(accs[p][REF_NAME], r["ref"], r)
            for t in TARGETS:
                row[f"mean_iou_{REF_NAME}_vs_{t}"] = round(
                    scores(confusion(r["ref"], r["gt"][t], r["pm"]))["mean_iou"], 2)
            img_rows.append(row)
        print(f"    without {p} ({time.time() - t1:.0f} s): " + " | ".join(
            f"{m} {scores(accs[p][m]['cm']['refined'])['mean_iou']:.2f}" for m in methods)
            + "  (mean IoU vs refined)", flush=True)

    tot = {}
    for m in methods:
        acc = new_acc()
        for p in plants:
            for t in TARGETS:
                acc["cm"][t] += accs[p][m]["cm"][t]
            for g in GROUP_EXPECTED:
                acc["grp"][g] += accs[p][m]["grp"][g]
            acc["les"] += accs[p][m]["les"]
            acc["spots"] += accs[p][m]["spots"]
        tot[m] = acc

    rows = []
    for m in methods:
        for p in plants + ["ALL"]:
            acc = tot[m] if p == "ALL" else accs[p][m]
            for t in TARGETS:
                s = scores(acc["cm"][t])
                rows.append({"method": m, "target": t, "plant_left_out": p,
                             "photos": len(recs) if p == "ALL" else sum(r["plant"] == p for r in recs),
                             "pixels": int(acc["cm"][t][1:, :].sum()),
                             **{k: round(s[k], 2) for k in ("iou_green", "iou_brown", "iou_yellow", "mean_iou",
                                                            "accuracy")},
                             "pct_pale_as_brown": pct(acc["grp"]["pale"]),
                             "pct_dark_as_brown": pct(acc["grp"]["dark"]),
                             "pct_vivid_chlorosis_as_yellow": pct(acc["grp"]["vivid_chlorosis"]),
                             "lesion_recall_pct": pct(acc["les"]), "real_lesions": int(acc["les"][1]),
                             "small_brown_spots": int(acc["spots"][0]),
                             "brown_spots_without_gt": int(acc["spots"][1]), "chosen": ""})

    # --- decision: with lesion rescue unless --no-lesions. The IoU cannot decide it: the ground
    # truth has almost no small spots (the original cleaning erased them before the annotator
    # corrected) and in the visual review ~85 % of the spots marked "without GT" are real lesions.
    s_with = scores(tot["v2_refined_with_lesions"]["cm"]["refined"])["mean_iou"]
    s_without = scores(tot["v2_refined_no_lesions"]["cm"]["refined"])["mean_iou"]
    best = "v2_refined_no_lesions" if a.no_lesions else "v2_refined_with_lesions"
    for r in rows:
        r["chosen"] = "yes" if r["method"] == best else ""
    write_csv(os.path.join(P.out, "color_evaluation_lopo.csv"), rows)
    write_csv(os.path.join(P.out, "color_evaluation_lopo_per_image.csv"), img_rows)
    for t in TARGETS:
        print(f"\n    target: {'original labels' if t == 'original' else 'refined (dull yellow -> brown)'}")
        print(f"    {'method':28s} {'mean IoU':>8s} {'green':>6s} {'brown':>6s} {'yellow':>6s} {'acc.':>6s} | "
              f"{'pale->brown':>12s} {'dark->brown':>12s} {'vivid->yel.':>11s} {'GT lesions':>14s} "
              f"{'spots (no GT)':>16s}")
        for r in rows:
            if r["plant_left_out"] == "ALL" and r["target"] == t:
                print(f"    {r['method']:28s} {r['mean_iou']:8.2f} {r['iou_green']:6.1f} {r['iou_brown']:6.1f} "
                      f"{r['iou_yellow']:6.1f} {r['accuracy']:6.2f} | {r['pct_pale_as_brown']:11.1f}% "
                      f"{r['pct_dark_as_brown']:11.1f}% {r['pct_vivid_chlorosis_as_yellow']:10.1f}% "
                      f"{r['lesion_recall_pct']:6.1f}% of {r['real_lesions']:3d} {r['small_brown_spots']:7d} "
                      f"({r['brown_spots_without_gt']:4d}){'  <- chosen' if r['chosen'] else ''}")

    # --- final model with all the corrected photos (refined labels) ---
    X, y, w = train_set(recs, "refined")
    clf = fit(X, y)
    import joblib
    bundle = {
        "version": 2, "model": clf, "features": list(FEATURES), "classes": {int(c): NAMES[c] for c in CLS},
        "variant": best, "labels": "refined", "lesions": best.endswith("with_lesions"),
        "prior_weights": [float(v) for v in w], "prior_exp": K.PRIOR_EXP,
        "smoothing_sigma": K.SMOOTH_SIGMA, "min_speck_px": cu.C.MIN_CLASS_PX,
        "c_vivid": K.C_VIVID, "lesion": {"min": K.LES_MIN, "max": K.LES_MAX, "ring": K.LES_RING,
                                         "ring_green": K.LES_RING_GREEN, "ring_background": K.LES_RING_BACKGROUND,
                                         "brown_core": K.LES_CORE, "edge_px": K.LES_EDGE, "delta_a": K.LES_DA},
        "samples_per_class_and_photo": K.SAMPLE_PER_CLASS, "hgb": K.HGB,
        "annotator": a.annotator, "photos": [r["name"] for r in recs],
        "lopo": {f"{r['method']}_vs_{r['target']}": r["mean_iou"] for r in rows if r["plant_left_out"] == "ALL"},
        "note": "features of the smoothed RGB crop (sigma 1.5, color_utils.plant_color): "
                "OpenCV H,S,V and L,a,b (uint8) + r,g,b / (r+g+b). Trained with the annotator's corrections "
                f"refined: yellow with Lab chroma < {K.C_VIVID:g} -> brown.",
    }
    os.makedirs(P.models, exist_ok=True)
    joblib.dump(bundle, P.color_model(), compress=3)
    print(f"\n[*] Used: {best} (mean IoU vs refined: with lesions {s_with:.2f}, without {s_without:.2f}) | "
          f"final model ({len(y):,d} samples, {clf.n_iter_} iter) in {P.color_model()}")
    print(f"[OK] Colour classifier trained in {time.time() - t0:.0f} s")


def cmd_train(a):
    ensure_contour(a)
    train_color(a)


# ==========================================
# 3. LABEL
# ==========================================

def tile(b, lab, size, text):
    return cu.label_tile(cu.tint(b, cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST), 0.6), text)


def cmd_label(a):
    import joblib
    import torch
    import leaf_autolabel_sam as sam
    v3_path = os.path.join(P.models, h.C.MODEL_FILENAME)
    sam_path = os.path.join(P.models, sam.S.MODEL_FILENAME)
    for p in (P.color_model(), v3_path, sam_path):
        if not os.path.exists(p):
            raise SystemExit(f"[!] Missing {p}: run 'train' (or 'all').")
    bundle = joblib.load(P.color_model())
    if bundle.get("version", 1) < 2 or "model" not in bundle:
        raise SystemExit("[!] The saved colour classifier is not a v2 bundle: run 'train' (or 'all').")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3 = joblib.load(v3_path)
    model = sam.load_tuned(sam_path, device) if device.type == "cuda" else None
    if model is None:
        print("[!] No GPU: the contour is made with v3 only.")
    print(f"[*] Colour: {bundle['variant']} (LOPO mean IoU vs refined "
          f"{bundle['lopo'][bundle['variant'] + '_vs_refined']:.2f})")
    corr = corrections(a.annotator)
    mroot = os.path.join(P.out, "masks")
    sroot = os.path.join(P.out, "annotator_suggestions")
    pdir = os.path.join(P.out, "panels")
    os.makedirs(pdir, exist_ok=True)
    photos = all_photos()
    if not photos:
        raise SystemExit(f"[!] No photos in {P.dataset}/plant_*/visit_*/*.JPG")
    rows = []
    for plant, visit, fname, ip in photos:
        t0 = time.time()
        base = os.path.splitext(fname)[0]
        mdir = os.path.join(mroot, plant, "dataset", "masks")
        odir = os.path.join(mroot, plant, "dataset", "overlays")
        os.makedirs(mdir, exist_ok=True)
        os.makedirs(odir, exist_ok=True)
        img, profile = cu.read_image(ip)
        row = {"plant": plant, "visit": visit, "file": fname}
        cp = corr.get(mask_name(fname))
        n_les = ""
        if cp:
            shutil.copyfile(cp, os.path.join(mdir, mask_name(fname)))      # identical to the correction
            full = cu.read_mask(cp)
            pm = full > 0
            col = cu.plant_color(img, pm)
            y0, y1, x0, x1 = col["box"]
            lab = full[y0:y1, x0:x1]
            row["origin"] = f"corrected ({a.annotator})"
            # suggestion to review (it does not replace the correction)
            sdir = os.path.join(sroot, plant, "dataset")
            os.makedirs(os.path.join(sdir, "masks"), exist_ok=True)
            os.makedirs(os.path.join(sdir, "overlays"), exist_ok=True)
            sug = full.copy()
            sug[y0:y1, x0:x1] = refine_targets(lab, col)
            cu.save_mask(sug, os.path.join(sdir, "masks", mask_name(fname)), profile)
            cu.save_overlay(img, sug, os.path.join(sdir, "overlays", base + "_overlay.jpg"))
            row["suggestion_yellow_to_brown_px"] = int(np.count_nonzero(sug != full))
        else:
            Hh, Ww = img.shape[:2]
            small, _ = h.resize_to_work(img)
            valid = h.valid_area(small)
            pr, guide, _ = h.predict_prob(v3, small, valid)
            coarse = sam.v3_full_mask(pr, guide, valid, (Hh, Ww), (v3["t_high"], v3["t_low"]))
            if model is not None:
                pr_full = cv2.resize(pr, (Ww, Hh), interpolation=cv2.INTER_LINEAR)
                vfull = cv2.resize(valid.astype(np.uint8), (Ww, Hh), interpolation=cv2.INTER_NEAREST) > 0
                pm = sam.refine(model, img, pr_full, coarse, vfull, device)
            else:
                pm = coarse
            pm, _ = cu.drop_marker(pm)
            col = cu.plant_color(img, pm)
            lab, n_les = predict_labels(bundle, col["crop"], col["pm"])
            y0, y1, x0, x1 = col["box"]
            full = np.zeros(pm.shape, np.uint8)
            full[y0:y1, x0:x1] = lab
            cu.save_mask(full, os.path.join(mdir, mask_name(fname)), profile)
            row["origin"] = ("automatic (v3+SAM + HGB colour v2)" if model is not None
                             else "automatic (v3 + HGB colour v2)")
            row["suggestion_yellow_to_brown_px"] = ""
        cu.save_overlay(img, full, os.path.join(odir, base + "_overlay.jpg"))
        row["marked_lesions"] = n_les
        for g, v in group_stats(lab, color_groups(col)).items():
            row[f"pct_{g}_as_{NAMES[GROUP_EXPECTED[g]]}"] = pct(v)
        row.update(cu.metrics(col, lab, img.shape))
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        # panel: photo | mask
        crop = col["crop"]
        s = 420 / float(crop.shape[1])
        size = (420, max(1, int(crop.shape[0] * s)))
        b = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        tiles = [cu.label_tile(b.copy(), "photo"),
                 tile(b, lab, size, f"corrected ({a.annotator})" if cp else "HGB v2")]
        cv2.imwrite(os.path.join(pdir, f"{plant}_{base}.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"[+] {plant} {visit[6:]} {row['origin']:35s} | green {row['pct_green']:5.1f} yellow "
              f"{row['pct_yellow']:5.1f} brown {row['pct_brown']:5.1f} | lesions {n_les!s:>4s} | "
              f"{row['seconds']} s", flush=True)
    write_csv(os.path.join(P.out, "metrics_summary.csv"), rows)
    cu.series_figure(rows, os.path.join(P.out, "composition_per_visit.png"))
    print(f"[OK] Masks in {mroot} | suggestions for {a.annotator} in {sroot} | metrics in metrics_summary.csv")


def main():
    ap = argparse.ArgumentParser(description="3-class auto-labelling with the HSV HistGradientBoosting "
                                             "colour classifier (v2)")
    ap.add_argument("command", choices=("train", "label", "all"))
    ap.add_argument("--annotator", default=K.ANNOTATOR, help="annotator whose corrected masks are used")
    ap.add_argument("--dataset", default=DATASET, help="photos: <dataset>/<plant>/visit_<date>/*.JPG")
    ap.add_argument("--annotations", default=ANNOTATIONS,
                    help="3-class mask tree: <annotations>/<plant>/dataset/annotators/<annotator>/masks")
    ap.add_argument("--models", default=MODELS, help="folder of the trained models")
    ap.add_argument("--output", default=OUT, help="folder for every output")
    ap.add_argument("--steps", type=int, default=1500, help="SAM tuning steps (only with --retrain)")
    ap.add_argument("--jobs", type=int, default=h.C.WORKERS)
    ap.add_argument("--retrain", action="store_true",
                    help="retrain the v3 + SAM contour models instead of reusing the ones in --models")
    ap.add_argument("--no-lesions", action="store_true", help="do not mark small lesions as brown")
    a = ap.parse_args()
    P.dataset, P.annotations = os.path.abspath(a.dataset), os.path.abspath(a.annotations)
    P.models, P.out = os.path.abspath(a.models), os.path.abspath(a.output)
    cu.check_output(P.out, [P.dataset, P.annotations])
    os.makedirs(P.out, exist_ok=True)
    if a.command in ("train", "all"):
        cmd_train(a)
    if a.command in ("label", "all"):
        cmd_label(a)


if __name__ == "__main__":
    main()
