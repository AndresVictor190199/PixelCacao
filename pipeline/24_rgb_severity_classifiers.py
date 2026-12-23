"""
24_rgb_severity_classifiers.py
==============================
LIBRARY (+ a small main): the seven per-pixel colour classifiers that the
Plant Methods paper compares (healthy / chlorotic / necrotic on the RGB
photo), all evaluated on the same pixels. Script 25 imports it to
measure how far each classifier's severity moves under camera colour drift;
the future accuracy script will import it to score them on the held-out
reference points.

INPUT (read only; nothing is written inside hsv_hgb_v2_classifier/)
-----
  paths.CLASSIFIER_PHOTOS        the 32 RGB JPGs (same photos as data/)
  paths.CLASSIFIER_MASKS         3-class mask of every photo (0 bg, 1 green,
                                 2 brown, 3 yellow): the leaf contour of the
                                 tuned SAM 2.1 model, or the annotator's
                                 correction for the 15 corrected photos
  paths.CLASSIFIER_CORRECTIONS   the annotator's 15 corrected masks
                                 (plants 01-04) = the TRAINING labels
  paths.CLASSIFIER_COLOR_MODEL   the saved HGB v2 colour classifier

WHAT EVERY CLASSIFIER RECEIVES
------------------------------
The smoothed plant crop of hsv_hgb_v2_classifier (`color_utils.plant_color`,
Gaussian sigma 1.5 on the sRGB JPG), pixel by pixel, as uint8 sRGB. Each
classifier returns one class per pixel; severity is

    S = 100 * (N_chlorotic + N_necrotic) / N_leaf

The PER-PIXEL colour decision is what is compared. The spatial steps of the
deployed models (the 22/35 rule's S/V gating + propagation of undecided
pixels, and HGB v2's probability smoothing, speck merging and small-lesion
rescue) are NOT applied: they need whole images, and they act after the
colour decision that drift changes. That limit is stated in the paper.

THE SEVEN CLASSIFIERS
---------------------
  hsv_hue_rule      OpenCV hue H (0-179): H < 22 necrotic, 22 <= H < 35
                    chlorotic, else healthy; bleached dry leaf (Lab L >= 150,
                    chroma 3-8, hue 40-95 deg, S < 40) -> necrotic. The
                    per-pixel part of `color_utils.classify_hue_ranges`.
  cielab_centroid   nearest class centroid in CIELAB (Delta E 1976);
                    centroids = mean of the training pixels of each class.
  ycbcr_centroid    nearest class centroid in the (Cb, Cr) chroma plane of
                    YCbCr; luma Y is dropped on purpose (brightness-free).
  gaussian_mixture  one 3-component full-covariance Gaussian mixture per
                    class in CIELAB; class = argmax log-likelihood + log
                    prior, prior = class share of the training labels
                    attenuated with the same exponent as HGB v2 (0.7).
  rbf_svm           RBF-kernel support-vector machine on the 9 HGB v2
                    features (H, S, V, L, a, b, r, g, b normalised),
                    standardised. The kernel is approximated with Nystroem
                    (SVM_PARAMS) so that it can score the ~320 M perturbed
                    pixels of script 25; a linear SVM is fitted in that
                    space, one-vs-rest, and its scores become probabilities
                    by sigmoid (Platt) calibration with 3-fold CV. It is fitted
                    on a balanced subsample of the training sample
                    (SVM_PER_CLASS per class, seed 0) and decides with the same
                    attenuated prior correction as HGB v2 (prior^0.7).
                    Replaced the Random Forest on 2026-12-09: RF and HGB v2
                    agreed on > 99.8 % of pixels (same family: tree
                    ensembles), the SVM is a different family (kernel
                    margin, as in Serouart et al. 2022).
  hgb_v2            the saved HGB v2 colour model, prior^0.7, argmax (the
                    "raw" label of `to_labels`, before smoothing).
  m1_centroid       script 20's idea rebuilt on the leaf mask: nearest of
                    the plant's OWN Mission 1 centroids (CIELAB, Delta E 1976)
                    computed from its M1 3-class mask (refined with the same
                    chroma rule as the training labels). A class with fewer than
                    M1_MIN_PX pixels in M1 (CCN51 has almost no yellow at M1)
                    falls back to the pooled training centroid; the source is
                    written to the definitions table.

Why m1_centroid is rebuilt and not imported from script 20: the "brown" M1
centroids of script 20 are bluish/dark grey in all 8 plants (h_ab 201-266
deg, C* 4-15; outputs/baseline_severity_m1/tables/baseline_M1_masks.csv):
the prod_sam2 mask lets tarp and shadow in, so its necrosis reference is
tarp. Here the centroids come from the leaf contour of the 3-class masks.

TRAINING LABELS -- read before quoting any accuracy
---------------------------------------------------
The 15 corrected masks were corrected STARTING FROM a spatially cleaned hue map,
and the HGB v2 target is "refined" by a second rule (annotator's yellow with
Lab chroma < 40 -> brown). They are fine to FIT the classifiers, never to
score them: accuracy needs the independent held-out reference points of the
paper's ground-truth protocol. Every trained classifier here (all but
hsv_hue_rule and m1_centroid) is fitted on the refined labels, like HGB v2.

Fixed seeds: training sample = seed 0 (HGB also samples unrefined labels,
so its random stream differs), SVM subsample,
Nystroem and GMM random_state 0; calibration folds unshuffled. Same inputs -> same classifiers -> same numbers.

How far each label is from the rules is written to training_label_changes.csv:
disagreement between a reconstructed spatial hue map and saved labels, and the share that the chroma rule changed afterwards.

Usage (from pipeline/):
    python 24_rgb_severity_classifiers.py      writes classifier_definitions.csv
                                               and training_label_changes.csv
"""

import csv
import glob
import importlib.util
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent


def _import(path, name):
    """Loads a numbered script as a module (read only: its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


paths = _import(BASE / "paths.py", "paths")

# hsv_hgb_v2_classifier modules (their own folder on sys.path, as they expect)
if not paths.CLASSIFIER.exists():
    raise SystemExit(f"[!] Missing {paths.CLASSIFIER}")
sys.path.insert(0, str(paths.CLASSIFIER))
import autolabel_color_hsv_v2 as AV   # noqa: E402
import color_utils as CU              # noqa: E402

AV.P.dataset = str(paths.CLASSIFIER_PHOTOS)
AV.P.annotations = str(paths.CLASSIFIER_CORRECTIONS)

GREEN, BROWN, YELLOW = CU.GREEN, CU.BROWN, CU.YELLOW
CLASSES = (GREEN, BROWN, YELLOW)
CLASS_NAMES = {GREEN: "healthy", BROWN: "necrotic", YELLOW: "chlorotic"}

METHODS = ("hsv_hue_rule", "cielab_centroid", "ycbcr_centroid", "gaussian_mixture",
           "rbf_svm", "hgb_v2", "m1_centroid")
METHOD_LABEL = {"hsv_hue_rule": "HSV hue rule 22/35", "cielab_centroid": "CIELAB centroid",
                "ycbcr_centroid": "YCbCr (CbCr) centroid", "gaussian_mixture": "Gaussian mixture",
                "rbf_svm": "RBF SVM", "hgb_v2": "HGB v2",
                "m1_centroid": "M1-referenced centroid"}

M1_VISIT = "2026-07-06"
SESSIONS = {"2026-07-06": "M1", "2026-07-14": "M2", "2026-07-20": "M3", "2026-08-04": "M4"}
M1_MIN_PX = 2000               # fewer M1 pixels of a class -> pooled training centroid
PRIOR_EXP = AV.K.PRIOR_EXP     # 0.7, the attenuation of HGB v2
SAMPLE_PER_CLASS = AV.K.SAMPLE_PER_CLASS
TRAIN_SEED = AV.K.SEED         # 0
# RBF SVM: gamma = 1/9 = 1/(n_features x variance) on standardised features,
# i.e. scikit-learn's gamma="scale"; 300 Nystroem components; C = 1.
SVM_PARAMS = dict(gamma=1.0 / 9.0, n_components=300, C=1.0, calibration_cv=3)
SVM_PER_CLASS = 20_000         # balanced subsample of the training sample
SVM_CHUNK = 200_000            # pixels per block (Nystroem features are dense)
GMM_PARAMS = dict(n_components=3, covariance_type="full", reg_covar=1e-3, random_state=0)
CHUNK = 2_000_000

# same tables as 06_advanced_statistics.py / 07_full_metrics.py (README unit: mg/L)
DOSE = {"plant_01": 0.0, "plant_02": 0.5, "plant_03": 1.0, "plant_04": 1.5,
        "plant_05": 3.0, "plant_06": 0.0, "plant_07": 1.5, "plant_08": 3.0}
VARIETY = {"plant_01": "Nacional", "plant_02": "Nacional", "plant_03": "Nacional",
           "plant_04": "Nacional", "plant_05": "Nacional",
           "plant_06": "CCN51", "plant_07": "CCN51", "plant_08": "CCN51"}


# ==========================================================================
# LINEAR LIGHT (IEC 61966-2-1 sRGB transfer)
# ==========================================================================
def srgb_to_linear(u8):
    x = np.asarray(u8, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin):
    """Linear [0,1] float -> sRGB float [0,1] (clipped, not quantized)."""
    lin = np.clip(np.asarray(lin, np.float32), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055).astype(np.float32)


def linear_to_srgb_u8(lin):
    """What the camera would have written: re-encoded, clipped and quantized to 8 bits."""
    return np.round(linear_to_srgb(lin) * 255.0).astype(np.uint8)


def lab_of_linear(lin):
    """CIELAB (L* 0-100, a*, b*) of linear-RGB colours (..., 3), float precision."""
    s = linear_to_srgb(np.asarray(lin, np.float32).reshape(-1, 1, 3))
    return cv2.cvtColor(s, cv2.COLOR_RGB2Lab).reshape(np.shape(lin))


# ==========================================================================
# COLOUR SPACES OF uint8 sRGB PIXELS (N, 3)
# ==========================================================================
def _img(px):
    return np.ascontiguousarray(np.asarray(px, np.uint8).reshape(-1, 1, 3))


def lab_cie(px):
    """CIELAB in CIE units from the 8-bit OpenCV Lab (L*255/100, a+128, b+128)."""
    lab = cv2.cvtColor(_img(px), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1:] -= 128.0
    return lab


def cbcr(px):
    ycrcb = cv2.cvtColor(_img(px), cv2.COLOR_RGB2YCrCb).reshape(-1, 3).astype(np.float32)
    return ycrcb[:, [2, 1]]                                          # (Cb, Cr)


def hgb_features(px):
    """The 9 HGB v2 features, computed by HGB v2's own function."""
    im = _img(px)
    return AV.features(im, np.ones(im.shape[:2], bool))


def nearest(x, centroids):
    """Index of the nearest centroid (Euclidean) for each row of x."""
    d = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    return np.argmin(d, axis=1)


# ==========================================================================
# PHOTOS AND CAPTURES
# ==========================================================================
def photos():
    """[{plant, visit, session, photo, path, mask}] of the 32 photos, sorted."""
    out = []
    for ip in sorted(glob.glob(str(paths.CLASSIFIER_PHOTOS / "plant_*" / "visit_*" / "*.JPG"))):
        p = Path(ip)
        plant, visit = p.parent.parent.name, p.parent.name.replace("visit_", "")
        out.append(dict(plant=plant, visit=visit, session=SESSIONS[visit], photo=p.name, path=p,
                        mask=paths.classifier_mask(plant, p.name)))
    expected = {(f"plant_{i:02d}", f"M{j}") for i in range(1, 9) for j in range(1, 5)}
    if len(out) != 32 or {(r["plant"], r["session"]) for r in out} != expected:
        raise SystemExit(f"[!] Expected one photo per tray and session, 32 photos in {paths.CLASSIFIER_PHOTOS}, found {len(out)}")
    for r in out:
        if not r["mask"].exists():
            raise SystemExit(f"[!] Missing 3-class mask {r['mask']}: run "
                             f"'python autolabel_color_hsv_v2.py label' in {paths.CLASSIFIER}")
    return out


def load_capture(rec):
    """(img RGB uint8, 3-class mask uint8, plant_color dict) of one photo."""
    img, _ = CU.read_image(str(rec["path"]))
    mask = CU.read_mask(str(rec["mask"]))
    if img is None or mask is None or mask.shape != img.shape[:2]:
        raise SystemExit(f"[!] Cannot read {rec['path']} / {rec['mask']}")
    col = CU.plant_color(img, mask > 0)
    return img, mask, col


# ==========================================================================
# TRAINING DATA (refined labels of the 15 corrected photos)
# ==========================================================================
def development_masks():
    return {r["mask"].name for r in photos()
            if r["plant"] in {"plant_01", "plant_02", "plant_03", "plant_04"}
            and (r["plant"], r["session"]) != ("plant_03", "M3")}


def training_pixels(annotator=paths.CLASSIFIER_ANNOTATOR, verbose=True):
    """
    Capped sample of the smoothed crop: up to SAMPLE_PER_CLASS pixels per
    class and photo (seed 0, refined labels, same cap as HGB v2, different draws).
    Returns dict(rgb (M,3) uint8, y (M,), plant (M,), counts (3,) refined
    label pixels per class in CLASSES order, photos [names]).
    """
    rng = np.random.default_rng(TRAIN_SEED)
    rgb, ys, plants, names = [], [], [], []
    counts = np.zeros(len(CLASSES), np.int64)
    corr = AV.corrections(annotator)
    if not corr:
        raise SystemExit(f"[!] No corrections of {annotator} in {paths.CLASSIFIER_CORRECTIONS}")
    if set(corr) != development_masks():
        raise ValueError("Corrections differ from the 15 development photographs of this study")
    for name, mp in corr.items():
        plant = AV.plant_of(mp)
        img, _ = CU.read_image(AV.photo_of(plant, name))
        g = CU.read_mask(mp)
        col = CU.plant_color(img, g > 0)
        y0, y1, x0, x1 = col["box"]
        refined = AV.refine_targets(g[y0:y1, x0:x1], col)
        pm = col["pm"]
        y = refined[pm]
        px = col["crop"][pm]
        counts += AV.class_counts(y)
        for c in CLASSES:
            ic = np.flatnonzero(y == c)
            if ic.size:
                sel = rng.choice(ic, min(ic.size, SAMPLE_PER_CLASS), replace=False)
                rgb.append(px[sel])
                ys.append(y[sel])
                plants.append(np.full(sel.size, plant))
        names.append(name)
        if verbose:
            print(f"    training: {plant} {name}", flush=True)
    return dict(rgb=np.concatenate(rgb), y=np.concatenate(ys), plant=np.concatenate(plants),
                counts=counts, photos=names)


# ==========================================================================
# THE CLASSIFIERS
# ==========================================================================
class Classifiers:
    """Fit once with `fit(train)`; then `predict(method, px, plant)` -> classes."""

    def __init__(self):
        self.cls = np.array(CLASSES, np.uint8)
        self.m1 = {}            # plant -> (3,3) centroids, list of sources
        self.fitted = False

    # --- fitting ---------------------------------------------------------
    def load_hgb(self, expected_masks):
        """Load only the saved per-pixel HGB, including its prior correction."""
        import joblib
        bundle = joblib.load(paths.CLASSIFIER_COLOR_MODEL)
        if bundle.get("version", 1) < 2:
            raise SystemExit("[!] The saved colour model is not HGB v2: retrain it in hsv_hgb_v2_classifier/")
        if (sorted(bundle["photos"]) != sorted(expected_masks) or bundle["labels"] != "refined"
                or bundle["samples_per_class_and_photo"] != SAMPLE_PER_CLASS or bundle["prior_exp"] != PRIOR_EXP):
            raise ValueError("Saved HGB training metadata differs from the study design")
        self.hgb = bundle["model"]
        self.hgb_w = np.array(bundle["prior_weights"], np.float32) ** bundle["prior_exp"]
        self.hgb_exp = bundle["prior_exp"]

    def fit(self, train):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.kernel_approximation import Nystroem
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC
        from sklearn.mixture import GaussianMixture
        X_rgb, y = train["rgb"], train["y"]
        lab = lab_cie(X_rgb)
        cc = cbcr(X_rgb)
        self.lab_centroids = np.stack([lab[y == c].mean(0) for c in CLASSES])
        self.cbcr_centroids = np.stack([cc[y == c].mean(0) for c in CLASSES])
        share = train["counts"] / train["counts"].sum()
        self.log_prior = PRIOR_EXP * np.log(share)
        self.gmm = [GaussianMixture(**GMM_PARAMS).fit(lab[y == c]) for c in CLASSES]
        sample_counts = AV.class_counts(y)
        rng = np.random.default_rng(TRAIN_SEED)
        sub = np.concatenate([rng.choice(np.flatnonzero(y == c), min(SVM_PER_CLASS, int((y == c).sum())),
                                         replace=False) for c in CLASSES])
        svm = make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", gamma=SVM_PARAMS["gamma"], n_components=SVM_PARAMS["n_components"],
                     random_state=0),
            LinearSVC(C=SVM_PARAMS["C"], random_state=0, max_iter=10_000))
        self.svm = CalibratedClassifierCV(svm, method="sigmoid", cv=SVM_PARAMS["calibration_cv"],
                                          ensemble=False).fit(hgb_features(X_rgb[sub]), y[sub])
        self.svm_w = AV.prior_weights(train["counts"], AV.class_counts(y[sub])) ** PRIOR_EXP
        self.svm_n = int(len(sub))
        self.svm_counts = [int(n) for n in AV.class_counts(y[sub])]
        self.load_hgb(train["photos"])
        if not np.allclose(self.hgb_w, AV.prior_weights(train["counts"], sample_counts) ** PRIOR_EXP):
            raise ValueError("Saved HGB priors are inconsistent with the refined class counts")
        self.train_info = dict(pixels=int(len(y)), photos=len(train["photos"]),
                               counts=[int(v) for v in train["counts"]],
                               sample=[int(v) for v in sample_counts])
        self.fitted = True
        return self

    def set_m1(self, plant, m1_px, m1_labels):
        """Plant's own M1 centroids from the smoothed M1 crop and its 3-class mask."""
        lab = lab_cie(m1_px)
        cents, src = [], []
        for i, c in enumerate(CLASSES):
            sel = m1_labels == c
            if sel.sum() >= M1_MIN_PX:
                cents.append(lab[sel].mean(0))
                src.append(f"M1 of {plant} ({int(sel.sum())} px)")
            else:
                cents.append(self.lab_centroids[i])
                src.append(f"pooled training centroid (M1 had {int(sel.sum())} px)")
        self.m1[plant] = (np.stack(cents), src)

    # --- prediction --------------------------------------------------------
    def _proba_argmax(self, model, X, weights, chunk=CHUNK):
        order = [list(model.classes_).index(c) for c in CLASSES]
        out = np.empty(len(X), np.uint8)
        for i in range(0, len(X), chunk):
            p = model.predict_proba(X[i:i + chunk])[:, order] * weights
            out[i:i + chunk] = self.cls[np.argmax(p, axis=1)]
        return out

    def predict(self, method, px, plant=None):
        px = np.asarray(px, np.uint8).reshape(-1, 3)
        if method == "hsv_hue_rule":
            hsv = cv2.cvtColor(_img(px), cv2.COLOR_RGB2HSV).reshape(-1, 3)
            out = CU.range_class(hsv[:, 0].astype(np.int16))
            lab8 = cv2.cvtColor(_img(px), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
            a, b = lab8[:, 1] - 128.0, lab8[:, 2] - 128.0
            chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a))
            pale = ((lab8[:, 0] >= CU.C.PALE_L) & (chroma >= CU.C.PALE_C[0]) & (chroma < CU.C.PALE_C[1])
                    & (hue >= CU.C.PALE_HUE[0]) & (hue < CU.C.PALE_HUE[1]) & (hsv[:, 1] < CU.C.S_MIN))
            out[pale] = BROWN
            return out
        if method == "hgb_v2" and hasattr(self, "hgb"):
            return self._proba_argmax(self.hgb, hgb_features(px), self.hgb_w)
        if not self.fitted:
            raise RuntimeError("Classifiers.fit() first")
        if method == "cielab_centroid":
            return self.cls[nearest(lab_cie(px), self.lab_centroids)]
        if method == "ycbcr_centroid":
            return self.cls[nearest(cbcr(px), self.cbcr_centroids)]
        if method == "gaussian_mixture":
            lab = lab_cie(px)
            ll = np.stack([g.score_samples(lab) for g in self.gmm], axis=1) + self.log_prior
            return self.cls[np.argmax(ll, axis=1)]
        if method == "rbf_svm":
            return self._proba_argmax(self.svm, hgb_features(px), self.svm_w, SVM_CHUNK)
        if method == "m1_centroid":
            if plant not in self.m1:
                raise RuntimeError(f"no M1 centroids for {plant}: call set_m1() first")
            return self.cls[nearest(lab_cie(px), self.m1[plant][0])]
        raise ValueError(f"unknown method {method!r}; valid: {METHODS}")

    # --- definitions table (Table 3 of the paper) --------------------------
    def definitions(self):
        rows = []

        def add(m, param, value):
            rows.append({"method": m, "parameter": param, "value": value})

        add("hsv_hue_rule", "necrotic", f"OpenCV H < {CU.C.H_BROWN_MAX}")
        add("hsv_hue_rule", "chlorotic", f"{CU.C.H_BROWN_MAX} <= H < {CU.C.H_YELLOW_MAX}")
        add("hsv_hue_rule", "healthy", f"H >= {CU.C.H_YELLOW_MAX}")
        add("hsv_hue_rule", "bleached dry leaf -> necrotic",
            f"Lab8 L >= {CU.C.PALE_L}, chroma {CU.C.PALE_C}, hue {CU.C.PALE_HUE} deg, S < {CU.C.S_MIN}")
        for i, c in enumerate(CLASSES):
            L, a, b = self.lab_centroids[i]
            add("cielab_centroid", f"centroid {CLASS_NAMES[c]} (L*, a*, b*)", f"{L:.2f}, {a:.2f}, {b:.2f}")
            cb, cr = self.cbcr_centroids[i]
            add("ycbcr_centroid", f"centroid {CLASS_NAMES[c]} (Cb, Cr)", f"{cb:.2f}, {cr:.2f}")
            add("gaussian_mixture", f"log prior {CLASS_NAMES[c]} (x{PRIOR_EXP:g})", f"{self.log_prior[i]:.4f}")
            add("rbf_svm", f"prior weight {CLASS_NAMES[c]} (^{PRIOR_EXP:g})", f"{self.svm_w[i]:.4f}")
            add("hgb_v2", f"prior weight {CLASS_NAMES[c]} (^{self.hgb_exp:g})", f"{self.hgb_w[i]:.4f}")
        add("gaussian_mixture", "components per class", str(GMM_PARAMS))
        add("rbf_svm", "parameters", f"StandardScaler + Nystroem RBF + LinearSVC + sigmoid calibration; "
                                     f"{SVM_PARAMS}")
        add("rbf_svm", "training subsample", f"{self.svm_n} px ({SVM_PER_CLASS} per class, seed {TRAIN_SEED})")
        add("hgb_v2", "model", f"saved bundle {paths.CLASSIFIER_COLOR_MODEL.name}")
        for plant in sorted(self.m1):
            cents, src = self.m1[plant]
            for i, c in enumerate(CLASSES):
                L, a, b = cents[i]
                add("m1_centroid", f"{plant} {CLASS_NAMES[c]} (L*, a*, b*)", f"{L:.2f}, {a:.2f}, {b:.2f}  [{src[i]}]")
        t = self.train_info
        for m in METHODS[1:6]:
            sample = self.svm_counts if m == "rbf_svm" else t["sample"]
            source = {"hgb_v2": "separate HGB draw", "rbf_svm": "SVM subsample"}.get(m, "shared capped draw")
            add(m, "training labels",
                f"{t['photos']} corrected photos (plants 01-04), refined; class pixels "
                f"(healthy, necrotic, chlorotic) = {t['counts']}; {source} = {sample}")
        return rows


def m1_samples():
    """{plant: (smoothed M1 leaf pixels (N, 3) uint8, refined M1 labels (N,))} of the 8 trays."""
    out = {}
    for r in photos():
        if r["visit"] == M1_VISIT:
            _, mask, col = load_capture(r)
            y0, y1, x0, x1 = col["box"]
            pm = col["pm"]
            # same class definition as the training labels: the corrected M1 masks
            # (plants 01-04) are copied UNREFINED by 'label', so refine them here
            labels = AV.refine_targets(mask[y0:y1, x0:x1], col)
            out[r["plant"]] = (col["crop"][pm], labels[pm])
    return out


def build(verbose=True):
    """Fitted Classifiers with the M1 centroids of the 8 plants."""
    t0 = time.time()
    if verbose:
        print("[*] Training pixels (refined labels of the corrected photos) ...", flush=True)
    clf = Classifiers().fit(training_pixels(verbose=verbose))
    for plant, (px, labels) in m1_samples().items():
        clf.set_m1(plant, px, labels)
    if verbose:
        print(f"[*] 7 classifiers ready in {time.time() - t0:.0f} s", flush=True)
    return clf


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def label_changes(annotator=paths.CLASSIFIER_ANNOTATOR):
    """Per corrected photo: reconstructed-to-saved disagreement and chroma relabelling.

    Only the CLASS of the pixels inside the corrected contour is compared; changes
    of the contour itself are not counted. Severities are % of leaf pixels.
    """
    rows = []
    for name, mp in AV.corrections(annotator).items():
        plant = AV.plant_of(mp)
        photo = Path(AV.photo_of(plant, name))
        img, _ = CU.read_image(str(photo))
        g = CU.read_mask(mp)
        col = CU.plant_color(img, g > 0)
        y0, y1, x0, x1 = col["box"]
        pm = col["pm"]
        stages = [s[pm] for s in (CU.classify_hue_ranges(col), g[y0:y1, x0:x1],
                                  AV.refine_targets(g[y0:y1, x0:x1], col))]
        rows.append({"plant": plant, "session": SESSIONS[photo.parent.name.replace("visit_", "")],
                     "photo": photo.name, "leaf_px": int(pm.sum()),
                     "px_reconstructed_vs_saved": int((stages[0] != stages[1]).sum()),
                     "px_changed_by_chroma_rule": int((stages[1] != stages[2]).sum()),
                     **{f"severity_{k}": round(100.0 * float((s != GREEN).mean()), 2)
                        for k, s in zip(("reconstructed", "saved", "refined"), stages)}})
    return rows


def main():
    clf = build()
    out = paths.rgb_drift("tables") / "classifier_definitions.csv"
    write_csv(out, clf.definitions())
    print(f"[OK] {out}")
    rows = label_changes()
    out = paths.rgb_drift("tables") / "training_label_changes.csv"
    write_csv(out, rows)
    n = sum(r["leaf_px"] for r in rows)
    print(f"[OK] {out}: reconstructed and saved classes differ for {100 * sum(r['px_reconstructed_vs_saved'] for r in rows) / n:.2f} % of the "
          f"leaf pixels, the chroma rule {100 * sum(r['px_changed_by_chroma_rule'] for r in rows) / n:.2f} %")


if __name__ == "__main__":
    main()
