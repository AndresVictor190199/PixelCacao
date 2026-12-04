"""
3-class auto-labelling (0 background, 1 green, 2 brown, 3 yellow) with a
per-pixel trained COLOUR CLASSIFIER (HistGradientBoosting on HSV + Lab +
normalised RGB) - VERSION 2.

Based on "otsu_trained_autolabel/autolabel_otsu.py". Everything is written
to "outputs/" next to this file. It only READS (modifies nothing in):
  - plant_dataset/                                     (photos)
  - chlorosis_3class_labeling/outputs/masks_3class/<plant>/dataset/
        annotators/<ANNOTATOR>/masks/                  (corrections, Gissel by default)
  - otsu_trained_autolabel/outputs/models/             (v3 + SAM already retrained with
        the same corrections; they are COPIED to outputs/models to reuse them)
  - functions of leaf_autolabel_sam.py, leaf_autolabel_v3.py,
    refine_colors.py and label_chlorosis.py (imported, not modified)

WHY THERE IS A VERSION 2 (diagnosis of v1; its masks, if present, are read
from outputs/v1_previous/ for comparison only)
  1) Pale dry leaves (cream/beige) -> yellow, and
  3) dark leaves/damage spots -> yellow or green:
     Gissel's 15 corrections changed only 0.3 % of the pixels of the
     automatic masks, which came from the 22/35 hue rule. Their classes are
     exact H bands (brown < 22 <= yellow < 35) at any brightness: the cream
     dry tissue (H~32, Lab chroma~27) and the dark olive (H~24, L~55-90)
     stayed as "yellow" and the classifier learned that. The hue does not
     tell a vivid yellow from a dull one; the Lab CHROMA does: real chlorosis
     has chroma ~52 and dry tissue ~20-37 (k-means of Gissel's yellow
     pixels), and at L < 80 100 % of the "yellow" has chroma < 40 (a dark
     yellow does not exist: it looks olive/brown).
  2) Small brown spots -> green: the classifier DID detect them (brown core
     with a yellow halo), but the cleaning (probabilities smoothed with
     sigma 2 + specks < 400 px touching another class -> neighbour) erased them all.

WHAT CHANGES IN V2
  a) Refined training labels (in memory only; Gissel's files are NOT touched
     and are still copied as they are): inside what Gissel marked yellow,
     Lab chroma < C_VIVID (40) -> brown ("dull yellow" = pale or dark dry
     tissue). The classifier is retrained with them.
  b) Lesions: on the UNSMOOTHED prediction, every non-green spot of
     LES_MIN..LES_MAX px surrounded by green (3 px ring: >= 60 % green,
     <= 30 % background) with a brown core (>= 20 %), >= 3 px from the
     contour border, redder than its ring (a* + 6) and not bluish is marked
     brown as a whole (core + halo) and the cleaning no longer erases it. The
     filters come from visually reviewing the marked spots that were not in
     the GT: without them half were leaf borders against the tarp/pot, veins
     or shadows; with them ~85 % are real lesions that Gissel did not paint.
     Attenuated prior correction (exponent 0.7): with the refined labels
     yellow is only ~1.7 % of the pixels and the full prior sent too much
     vivid chlorosis to green.
  c) HSV indices learned with the refined labels (and the original ones for
     comparison), with Lab L and chroma in addition to H, S and V.
  d) LOPO compares v1 (original labels) and v2 against BOTH targets
     (Gissel original and refined) and measures the three problems: % of
     dull pale and dark pixels that come out brown, % of vivid chlorosis that
     stays yellow and recall of small lesions.

STEPS (the "all" command = train + label):
  train   v3 + SAM contour (reused, or --retrain) + colour classifier + LOPO
          + HSV indices
  label   the 32 photos (the corrected ones are copied as they are) + overlays +
          panels (photo | v2 | v1 | otsu) + zoom_panels + metrics_summary.csv
          + gissel_suggestions/ (the 15 corrections with rule a) applied,
          ONLY for Gissel to review; they replace nothing)

Usage (from the cacao_seedlings_models folder):
  python hsv_classifier_autolabel/autolabel_color_hsv.py all
  python hsv_classifier_autolabel/autolabel_color_hsv.py train [--retrain]
  python hsv_classifier_autolabel/autolabel_color_hsv.py label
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
import importlib.util

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import leaf_autolabel_v3 as h  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("refine_colors", os.path.join(ROOT, "color_refinement_kmeans_otsu", "refine_colors.py"))
EC = _load("label_chlorosis", os.path.join(ROOT, "chlorosis_3class_labeling", "label_chlorosis.py"))

DATASET = os.path.join(ROOT, "plant_dataset")
MASK3 = os.path.join(ROOT, "chlorosis_3class_labeling", "outputs", "masks_3class")
OLD_SAM = os.path.join(ROOT, "leaf_autolabel_sam_trial")
OTSU_DIR = os.path.join(ROOT, "otsu_trained_autolabel")
OTSU_MODELS = os.path.join(OTSU_DIR, "outputs", "models")
OTSU_MASKS = os.path.join(OTSU_DIR, "outputs", "masks")
OUT = os.path.join(HERE, "outputs")
MODELS = os.path.join(OUT, "models")
COLOR_MODEL = os.path.join(MODELS, "hsv_color_classifier.joblib")
V1_DIR = os.path.join(OUT, "v1_previous")
V1_MASKS = os.path.join(V1_DIR, "masks")
PROTECTED = [DATASET, MASK3, OLD_SAM, OTSU_DIR, V1_DIR,
             os.path.join(ROOT, "color_refinement_kmeans_otsu"),
             os.path.join(ROOT, "chlorosis_3class_labeling"),
             os.path.join(ROOT, "chlorosis_3class_retrained"),
             os.path.join(ROOT, "leaf_autolabel_trial")]

GREEN, BROWN, YELLOW = EC.GREEN, EC.BROWN, EC.YELLOW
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


# variants evaluated in LOPO: (name, training labels, lesions, prior exponent)
CONFIGS = [("v1_gissel_original", "gissel", False, 1.0),          # = version 1
           ("v2_refined_no_lesions", "refined", False, K.PRIOR_EXP),
           ("v2_refined_with_lesions", "refined", True, K.PRIOR_EXP)]
REF_NAME = "reference_rules_22_35"
TARGETS = ("gissel", "refined")


# ==========================================
# DATA
# ==========================================

def check_out(path):
    o = os.path.normcase(os.path.abspath(path))
    for p in PROTECTED:
        p = os.path.normcase(os.path.abspath(p))
        if o == p or o.startswith(p + os.sep):
            raise SystemExit(f"[!] The output cannot be inside {p}")


def corrections(annotator):
    """{mask_file: path} of the annotator's corrections."""
    out = {}
    for p in sorted(glob.glob(os.path.join(MASK3, "plant_*", "dataset", "annotators", annotator, "masks", "*_mask.tif"))):
        out[os.path.basename(p)] = p
    return out


def all_photos():
    return RC.collect(DATASET, OLD_SAM)   # 32 photos with a previous contour


def mask_name(fname):
    return os.path.splitext(fname)[0] + "_mask.tif"


def photo_of(plant, mname):
    return glob.glob(os.path.join(DATASET, plant, "visit_*", mname.replace("_mask.tif", ".JPG")))[0]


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
    """a) Gissel's yellow with chroma < C_VIVID -> brown (pale or dark dry tissue)."""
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
    ver = np.bincount(ids, weights=(lab[ring] == GREEN).astype(np.float64), minlength=n)
    bg = np.bincount(ids, weights=(~pm[ring]).astype(np.float64), minlength=n)
    ok = cand & (ver >= K.LES_RING_GREEN * np.maximum(tot, 1)) & (bg <= K.LES_RING_BACKGROUND * np.maximum(tot, 1))
    ok[0] = False
    return ok[cc]


def lesion_mask(raw, pm, crop):
    """
    b) Lesions to mark brown: find_lesions spots on the raw prediction that
    also (visual audit of the ones that were not in the GT):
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
    caf = np.bincount(idx, weights=(raw == BROWN).ravel().astype(np.float64), minlength=n)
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
    ok = (caf >= K.LES_CORE * tot) & (dmin >= K.LES_EDGE) & (a_in - a_ring >= K.LES_DA) & (b_in >= 0)
    ok[0] = False
    return ok[cc]


def gt_lesion_mask(gt, pm):
    """Small lesions of the GT: non-green spots surrounded by green with >= LES_CORE brown."""
    les = find_lesions(gt, pm)
    n, cc = cv2.connectedComponents(les.astype(np.uint8), connectivity=8)
    if n <= 1:
        return les
    tot = np.maximum(np.bincount(cc.ravel(), minlength=n), 1)
    caf = np.bincount(cc.ravel(), weights=(gt == BROWN).ravel().astype(np.float64), minlength=n)
    ok = caf >= K.LES_CORE * tot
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
    P = np.empty((len(X), len(CLS)), np.float32)
    for i in range(0, len(X), K.CHUNK):
        P[i:i + K.CHUNK] = clf.predict_proba(X[i:i + K.CHUNK])
    order = [list(clf.classes_).index(c) for c in CLS]
    prob = np.zeros(pm.shape + (len(CLS),), np.float32)
    prob[pm] = P[:, order]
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
    lab = EC.finish(pm, lab)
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
# 1. CONTOUR
# ==========================================

def ensure_contour(a):
    import leaf_autolabel_sam as sam
    files = (h.C.MODEL_FILENAME, sam.S.MODEL_FILENAME)
    os.makedirs(MODELS, exist_ok=True)
    if not a.retrain:
        if all(os.path.exists(os.path.join(MODELS, f)) for f in files):
            print(f"[*] Contour: v3 + SAM models already present in {MODELS} (use --retrain to repeat)")
            return
        if all(os.path.exists(os.path.join(OTSU_MODELS, f)) for f in files):
            for f in files:
                shutil.copyfile(os.path.join(OTSU_MODELS, f), os.path.join(MODELS, f))
            ev = os.path.join(OTSU_MODELS, "cv_evaluation", "summary.json")
            if os.path.exists(ev):
                shutil.copyfile(ev, os.path.join(MODELS, "reused_contour_evaluation.json"))
            print(f"[*] Contour: reusing v3 + SAM from {OTSU_MODELS} (trained with the corrections of "
                  f"{a.annotator}); copied to {MODELS}")
            return
    train_contour(a)


def train_contour(a):
    import leaf_autolabel_sam as sam
    corr = corrections(a.annotator)
    if not corr:
        raise SystemExit(f"[!] There are no corrections by {a.annotator} in {MASK3}")
    cdir = os.path.join(MODELS, "training_contours")
    paths = {}
    for name, p in corr.items():
        plant = p.split(os.sep)[-6]
        d = os.path.join(cdir, plant)
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, name)
        m = RC.read_mask(p)
        _, profile = RC.read_image(photo_of(plant, name))
        RC.save_mask((m > 0).astype(np.uint8), out, profile)        # 3 classes -> 0/1 contour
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
        sam.command_train(argparse.Namespace(dataset=DATASET, output=MODELS, steps=a.steps, jobs=a.jobs))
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
        plant = p.split(os.sep)[-6]
        ip = photo_of(plant, name)
        img, _ = RC.read_image(ip)
        g = RC.read_mask(p)
        col = EC.plant_color(img, g > 0)
        y0, y1, x0, x1 = col["box"]
        pm = col["pm"].copy()
        crop = col["crop"].copy()
        gts = {"gissel": g[y0:y1, x0:x1].copy()}
        gts["refined"] = refine_targets(gts["gissel"], col)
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
        ref = EC.classify(col, "ranges", None)                       # previous rule (22/35)
        rec["ref"] = ref
        recs.append(rec)
        del img, col, X
        c0, c1 = rec["counts"]["gissel"], rec["counts"]["refined"]
        print(f"    {plant} {rec['visit'][6:]}: {pm.sum():>9,d} px | Gissel yellow {c0[2]:>8,d} -> refined "
              f"{c1[2]:>8,d} ({c0[2] - c1[2]:,d} move to brown) | real lesions {lesion_hits(rec['gt']['refined'], rec['gt_les'])[1]:3d}"
              f" | {time.time() - t0:.1f} s", flush=True)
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
        "previous_rules": {"brown": "5 <= H < 22", "yellow": "22 <= H < 35", "green": "35 <= H <= 95",
                           "S_min": EC.C.S_MIN, "V_min": EC.C.V_MIN},
        "classes": table("refined"),
        "classes_gissel_original": table("gissel"),
    }
    with open(os.path.join(OUT, "learned_hsv_indices.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    for title, key in (("refined (v2, used for training)", "classes"), ("Gissel original (v1)", "classes_gissel_original")):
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
    """[small brown spots in the prediction, of them with nothing non-green in the GT]. Many of
    the "without GT" ones are real lesions that the GT lacks (the original cleaning erased them)."""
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


def train_color(a):
    t0 = time.time()
    print(f"[*] Colour: reading the corrections of {a.annotator} ...")
    recs = load_records(a.annotator)
    if not recs:
        raise SystemExit(f"[!] There are no corrections by {a.annotator} in {MASK3}")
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
        for target in ("gissel", "refined"):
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
                row[f"mean_iou_{REF_NAME}_vs_{t}"] = round(scores(confusion(r["ref"], r["gt"][t], r["pm"]))["mean_iou"], 2)
            img_rows.append(row)
        print(f"    without {p} ({time.time() - t1:.0f} s): " + " | ".join(
            f"{m} {scores(accs[p][m]['cm']['refined'])['mean_iou']:.2f}" for m in methods) + "  (IoU vs refined)", flush=True)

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
                             **{k: round(s[k], 2) for k in ("iou_green", "iou_brown", "iou_yellow", "mean_iou", "accuracy")},
                             "pct_pale_as_brown": pct(acc["grp"]["pale"]),
                             "pct_dark_as_brown": pct(acc["grp"]["dark"]),
                             "pct_vivid_chlorosis_as_yellow": pct(acc["grp"]["vivid_chlorosis"]),
                             "lesion_recall_pct": pct(acc["les"]), "real_lesions": int(acc["les"][1]),
                             "small_brown_spots": int(acc["spots"][0]),
                             "brown_spots_without_gt": int(acc["spots"][1]), "chosen": ""})

    # --- decision: with lesions unless --no-lesions. The IoU cannot decide it: the GT has almost
    # no small spots (the original cleaning erased them before Gissel corrected) and in the
    # visual audit ~85 % of the spots marked "without GT" are real lesions.
    s_with = scores(tot["v2_refined_with_lesions"]["cm"]["refined"])["mean_iou"]
    s_without = scores(tot["v2_refined_no_lesions"]["cm"]["refined"])["mean_iou"]
    best = "v2_refined_no_lesions" if a.no_lesions else "v2_refined_with_lesions"
    for r in rows:
        r["chosen"] = "yes" if r["method"] == best else ""
    with open(os.path.join(OUT, "color_evaluation_lopo.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(OUT, "color_evaluation_lopo_per_image.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(img_rows[0].keys()))
        wr.writeheader()
        wr.writerows(img_rows)
    for t in TARGETS:
        print(f"\n    target: {'Gissel original' if t == 'gissel' else 'refined (dull yellow -> brown)'}")
        print(f"    {'method':28s} {'mean IoU':>8s} {'green':>6s} {'brown':>6s} {'yellow':>6s} {'acc.':>6s} | "
              f"{'pale->brown':>12s} {'dark->brown':>12s} {'vivid->yel.':>11s} {'GT lesions':>14s} {'spots (no GT)':>16s}")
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
        "smoothing_sigma": K.SMOOTH_SIGMA, "min_speck_px": EC.C.MIN_CLASS_PX,
        "c_vivid": K.C_VIVID, "lesion": {"min": K.LES_MIN, "max": K.LES_MAX, "ring": K.LES_RING,
                                         "ring_green": K.LES_RING_GREEN, "ring_background": K.LES_RING_BACKGROUND,
                                         "brown_core": K.LES_CORE, "edge_px": K.LES_EDGE, "delta_a": K.LES_DA},
        "samples_per_class_and_photo": K.SAMPLE_PER_CLASS, "hgb": K.HGB,
        "annotator": a.annotator, "photos": [r["name"] for r in recs],
        "lopo": {f"{r['method']}_vs_{r['target']}": r["mean_iou"] for r in rows if r["plant_left_out"] == "ALL"},
        "note": "features of the smoothed RGB crop (sigma 1.5, refine_colors.plant_color): "
                "OpenCV H,S,V and L,a,b (uint8) + r,g,b / (r+g+b). Trained with Gissel's corrections "
                f"refined: yellow with Lab chroma < {K.C_VIVID:g} -> brown.",
    }
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(bundle, COLOR_MODEL, compress=3)
    print(f"\n[*] Used: {best} (IoU vs refined: with lesions {s_with:.2f}, without {s_without:.2f}) | final model "
          f"({len(y):,d} samples, {clf.n_iter_} iter) in {COLOR_MODEL}")
    print(f"[OK] Colour trained in {time.time() - t0:.0f} s")


def cmd_train(a):
    ensure_contour(a)
    train_color(a)


# ==========================================
# 3. LABEL
# ==========================================

def read_prev(root, plant, fname):
    p = os.path.join(root, plant, "dataset", "masks", mask_name(fname))
    return RC.read_mask(p) if os.path.exists(p) else None


def agreement(a, b):
    both = (a > 0) & (b > 0)
    return round(100.0 * np.count_nonzero(both & (a == b)) / max(np.count_nonzero(both), 1), 2)


def tile(b, lab, size, text):
    return RC.label_tile(EC.tint(b, cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST), 0.6), text)


def zoom_panel(crop, labs, path, size=520):
    """Window of size px (full resolution) where v2 and v1 differ the most: photo | v2 | v1."""
    diff = ((labs[0][1] != labs[1][1]) & (labs[0][1] > 0)).astype(np.float32)
    if diff.sum() == 0:
        return
    d = cv2.boxFilter(diff, -1, (size, size))
    cy, cx = np.unravel_index(np.argmax(d), d.shape)
    y0 = int(np.clip(cy - size // 2, 0, max(crop.shape[0] - size, 0)))
    x0 = int(np.clip(cx - size // 2, 0, max(crop.shape[1] - size, 0)))
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    b = crop[sl]
    tiles = [RC.label_tile(b.copy(), "photo (zoom)")] + [RC.label_tile(EC.tint(b, lab[sl], 0.55), t) for t, lab in labs]
    cv2.imwrite(path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def cmd_label(a):
    import joblib
    import torch
    import leaf_autolabel_sam as sam
    for p in (COLOR_MODEL, os.path.join(MODELS, h.C.MODEL_FILENAME), os.path.join(MODELS, sam.S.MODEL_FILENAME)):
        if not os.path.exists(p):
            raise SystemExit(f"[!] Missing {p}: run 'train' (or 'all').")
    bundle = joblib.load(COLOR_MODEL)
    if bundle.get("version", 1) < 2:
        raise SystemExit("[!] The saved classifier is v1: run 'train' (or 'all').")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3 = joblib.load(os.path.join(MODELS, h.C.MODEL_FILENAME))
    model = sam.load_tuned(os.path.join(MODELS, sam.S.MODEL_FILENAME), device) if device.type == "cuda" else None
    if model is None:
        print("[!] No GPU: the contour is made with v3 only.")
    print(f"[*] Colour: {bundle['variant']} (LOPO mean IoU vs refined "
          f"{bundle['lopo'][bundle['variant'] + '_vs_refined']:.2f})")
    corr = corrections(a.annotator)
    mroot = os.path.join(OUT, "masks")
    sroot = os.path.join(OUT, "gissel_suggestions")
    pdir = os.path.join(OUT, "panels")
    zdir = os.path.join(OUT, "zoom_panels")
    for d in (pdir, zdir):
        os.makedirs(d, exist_ok=True)
    # Yellow overlay fix: RC (this module) and EC.RC are two different copies of
    # refine_colors, and their CLASS_RGB only has green and brown. save_overlay is called on RC,
    # so RC.C must be updated (EC.RC.C is not enough) for class 3 to be painted.
    RC.C.CLASS_RGB = dict(EC.C.CLASS_RGB)
    EC.RC.C.CLASS_RGB = dict(EC.C.CLASS_RGB)
    assert set(RC.C.CLASS_RGB) == set(CLS), RC.C.CLASS_RGB
    rows = []
    for plant, visit, fname, ip, prev_mp, _ in all_photos():
        t0 = time.time()
        base = os.path.splitext(fname)[0]
        mdir = os.path.join(mroot, plant, "dataset", "masks")
        odir = os.path.join(mroot, plant, "dataset", "overlays")
        os.makedirs(mdir, exist_ok=True)
        os.makedirs(odir, exist_ok=True)
        img, profile = RC.read_image(ip)
        row = {"plant": plant, "visit": visit, "file": fname}
        cp = corr.get(mask_name(fname))
        n_les = ""
        if cp:
            shutil.copyfile(cp, os.path.join(mdir, mask_name(fname)))      # identical to the correction
            full = RC.read_mask(cp)
            pm = full > 0
            col = EC.plant_color(img, pm)
            y0, y1, x0, x1 = col["box"]
            lab = full[y0:y1, x0:x1]
            row.update(origin=f"corrected ({a.annotator})", contour_change_vs_previous_pct="")
            # suggestion to review (it does not replace the correction)
            sdir = os.path.join(sroot, plant, "dataset")
            os.makedirs(os.path.join(sdir, "masks"), exist_ok=True)
            os.makedirs(os.path.join(sdir, "overlays"), exist_ok=True)
            sug = full.copy()
            sug[y0:y1, x0:x1] = refine_targets(lab, col)
            RC.save_mask(sug, os.path.join(sdir, "masks", mask_name(fname)), profile)
            RC.save_overlay(img, sug, os.path.join(sdir, "overlays", base + "_overlay.jpg"))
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
            pm, _ = EC.drop_marker(pm)
            col = EC.plant_color(img, pm)
            lab, n_les = predict_labels(bundle, col["crop"], col["pm"])
            y0, y1, x0, x1 = col["box"]
            full = np.zeros(pm.shape, np.uint8)
            full[y0:y1, x0:x1] = lab
            RC.save_mask(full, os.path.join(mdir, mask_name(fname)), profile)
            prev = RC.read_mask(prev_mp) > 0
            change = 100.0 * np.count_nonzero(prev ^ pm) / max(np.count_nonzero(prev), 1)
            row.update(origin="automatic (v3+SAM + HGB colour v2)" if model is not None else "automatic (v3 + HGB colour v2)",
                       contour_change_vs_previous_pct=round(change, 2), suggestion_yellow_to_brown_px="")
        RC.save_overlay(img, full, os.path.join(odir, base + "_overlay.jpg"))
        row["marked_lesions"] = n_les
        for g, v in group_stats(lab, color_groups(col)).items():
            row[f"pct_{g}_as_{NAMES[GROUP_EXPECTED[g]]}"] = pct(v)
        v1 = read_prev(V1_MASKS, plant, fname)
        otsu = read_prev(OTSU_MASKS, plant, fname)
        v1c = v1[y0:y1, x0:x1] if v1 is not None else None
        if v1c is not None:
            for g, v in group_stats(v1c, color_groups(col)).items():
                row[f"v1_pct_{g}_as_{NAMES[GROUP_EXPECTED[g]]}"] = pct(v)
        row["class_agreement_vs_v1_pct"] = agreement(full, v1) if v1 is not None else ""
        row["class_agreement_vs_otsu_pct"] = agreement(full, otsu) if otsu is not None else ""
        row.update(EC.metrics(col, lab, img.shape))
        if v1c is not None:
            n = max(int(col["pm"].sum()), 1)
            for c in CLS:
                row[f"v1_pct_{NAMES[c]}"] = round(100.0 * np.count_nonzero(v1c[col["pm"]] == c) / n, 2)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        # panel: photo | v2 | v1 | otsu
        crop = col["crop"]
        s = 420 / float(crop.shape[1])
        size = (420, max(1, int(crop.shape[0] * s)))
        b = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        none = np.zeros_like(lab)
        tiles = [RC.label_tile(b.copy(), "photo"),
                 tile(b, lab, size, f"corrected ({a.annotator})" if cp else "new v2"),
                 tile(b, v1c if v1c is not None else none, size, "v1 HGB" if v1c is not None else "v1 (none)"),
                 tile(b, otsu[y0:y1, x0:x1] if otsu is not None else none, size, "otsu" if otsu is not None else "otsu (none)")]
        cv2.imwrite(os.path.join(pdir, f"{plant}_{base}.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not cp and v1c is not None:
            zoom_panel(crop, [("new v2", lab), ("v1 HGB", v1c)], os.path.join(zdir, f"{plant}_{base}.jpg"))
        print(f"[+] {plant} {visit[6:]} {row['origin']:35s} | green {row['pct_green']:5.1f} yellow "
              f"{row['pct_yellow']:5.1f} brown {row['pct_brown']:5.1f} | lesions {n_les!s:>4s} | agreement vs v1 "
              f"{row['class_agreement_vs_v1_pct']}% | {row['seconds']} s", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, "metrics_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    EC.series_figure(rows, os.path.join(OUT, "composition_per_visit.png"))
    print(f"[OK] Masks in {mroot} | suggestions for {a.annotator} in {sroot} | metrics in metrics_summary.csv")


def main():
    ap = argparse.ArgumentParser(description="3-class auto-labelling with a trained HSV colour classifier (v2)")
    ap.add_argument("command", choices=("train", "label", "all"))
    ap.add_argument("--annotator", default=K.ANNOTATOR)
    ap.add_argument("--steps", type=int, default=1500, help="SAM tuning steps (only with --retrain)")
    ap.add_argument("--jobs", type=int, default=h.C.WORKERS)
    ap.add_argument("--retrain", action="store_true",
                    help="retrain the v3 + SAM contour here instead of reusing the ones of 'otsu_trained_autolabel'")
    ap.add_argument("--no-lesions", action="store_true", help="do not mark small lesions as brown")
    a = ap.parse_args()
    check_out(OUT)
    os.makedirs(OUT, exist_ok=True)
    if a.command in ("train", "all"):
        cmd_train(a)
    if a.command in ("label", "all"):
        cmd_label(a)


if __name__ == "__main__":
    main()
