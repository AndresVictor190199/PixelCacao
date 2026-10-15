"""
12_mask_evaluation.py
=====================
Compares SEGMENTATION MODELS with each other, without computing any
vegetation index. The goal is to choose the right technique before
measuring anything again: if the mask is wrong, every index computed on it
inherits the error, and no later statistic can detect it.

THE FOUR CANDIDATES
-------------------
    spectral    The current method (script 02): triple Otsu criterion on
                NDVI, GNDVI and CI_RE in the MS cube, plus opening and region
                size filter. It is the mask with which everything delivered
                to date was computed.
    exg         Excess green on the RGB photo, Otsu threshold, and transfer
                to the MS frame by homography (script 11).
    sam2        Meta's SAM 2 on the RGB with a box prompt, same transfer.
    sam2_exg    Hybrid: SAM2 delimits WHERE the plant is, ExG decides WHICH
                pixel inside it is leaf. The intersection of both.

Why the hybrid deserves trying: the two methods fail for opposite and
complementary reasons. SAM2 fills the gaps between leaves (it brings in
pot, soil and shadow) but gets the outer limit of the object right. ExG
gets the edge of each leaf right but knows nothing about objects, so
anything green outside the plant -- weeds on the tarp, a leaf of a
neighboring plant that enters the frame -- gets through anyway. The
intersection trims each one with the strength of the other.

HOW IT IS MEASURED WITHOUT GROUND TRUTH
---------------------------------------
There are no hand-annotated masks, so an IoU against ground truth cannot
be computed. What can be done is to build a conservative COLOR REFERENCE on
the RGB, independent of the four methods, and measure against it.
Calibrated on these captures (see the HSV probe):

    SAFE_BACKGROUND  H 100-135, S > 50   -> blue tarp. 60-67 % of the frame.
                     The hue peak falls at H 102-109 in the three missions,
                     i.e. the reference does not move with the illumination.
    SAFE_LEAF        H  25-90,  S > 50, V > 30 -> unambiguous green. 6-10 %.
    AMBIGUOUS        the rest (~25 %): pot gray, specular reflection on the
                     tarp, deep shadow. Not used for judging.

From there come two numbers with different meanings:

    contamination = % of the mask that falls in SAFE_BACKGROUND.
        It is HARD evidence. A blue tarp pixel inside a leaf mask is an
        error, beyond any possible discussion.
    recall        = % of SAFE_LEAF that the mask captures.
        It is a LOWER bound of the real coverage: leaf in deep shadow falls
        in AMBIGUOUS, so a mask that captures it well gets no credit for
        it. It serves to compare methods with each other, not as an
        absolute percentage of recovered leaf.

HONESTY ABOUT THE BIAS: the reference is a color one, so by construction it
favors the methods that also look at color (exg, and sam2 to a lesser
extent). That is why it is NOT used as the only verdict. It is
complemented with two measures that do not depend on it:

    stability     coefficient of variation of the mask area for the SAME
                  plant across the 3 visits. Plants grow somewhat in two
                  weeks, but they do not change size by a factor of 2. A
                  high CV gives away a mask that responds to the
                  illumination of the capture instead of to the plant.
    cross IoU     how similar the methods are to each other. It does not
                  say who is right, it does say where they disagree.

and, above all, with visual inspection on real color, which is the only
test in which a human can directly judge what is leaf and what is not.

ALL MASKS ARE COMPARED RAW
--------------------------
Without shadow filter, without specular reflection filter and without
erosion. Those filters answer a different question ("which leaf pixel is
USABLE for radiometry") and applying them here would mix the two things.
The spectral mask is invoked with shadow_pct=0 and specular_pct=100 to
disable them so that the comparison is segmentation against segmentation.

Outputs in outputs/segmentation/ (see paths.py):
    <plant>_<visit>_masks.npz        the 4 masks in the MS frame, packed
                                     with np.packbits
    mask_evaluation.csv              one row per capture and method
    cross_iou.csv                    mean IoU matrix between methods
    confusion_matrix.csv             production masks vs the color reference
"""

import glob
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import paths

DATA = paths.DATA
MODELS = paths.MODELS

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]
METHODS = ["spectral", "exg", "sam2", "sam2_exg"]


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


seg = _import(BASE / "02_mask_and_indices.py", "seg")
mr = _import(BASE / "11_rgb_mask.py", "mr")


# --------------------------------------------------------------------------
# COLOR REFERENCE (independent of the four methods)
# --------------------------------------------------------------------------

def color_reference(rgb):
    """
    Classifies each RGB pixel as safe background / safe leaf / ambiguous.

    The thresholds are in OpenCV HSV (H in 0-179, not 0-359) and come from
    measuring the hue histogram on captures of the three missions, not from
    a theoretical value. See the header for the observed percentages.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    background = (H >= 100) & (H <= 135) & (S > 50)
    leaf = (H >= 25) & (H <= 90) & (S > 50) & (V > 30)
    return background, leaf


# --------------------------------------------------------------------------
# SAM2: loading and caching the predictor live in 11_rgb_mask.py
# (mr.sam2_predictor() / mr.segment_rgb_sam2()), shared with the rest of
# the framework so the caching logic is not duplicated in two scripts.
# --------------------------------------------------------------------------
# ONE CAPTURE: the four masks in the MS frame + their color reference
# --------------------------------------------------------------------------

def evaluate_capture(plant, visit, save_npz=True):
    folder = DATA / plant / f"visit_{visit}"
    nir = sorted(glob.glob(str(folder / "*_MS_NIR.TIF")))[0]
    prefix = Path(nir).name.replace("_NIR.TIF", "")

    rgb = np.array(Image.open(sorted(glob.glob(str(folder / "*_D.JPG")))[0]).convert("RGB"))
    band_g = tifffile.imread(str(folder / f"{prefix}_G.TIF"))
    cube = np.load(paths.cube(plant, visit))
    shape = cube.shape[:2]

    H, n_inliers = mr.register_rgb_to_ms(rgb, band_g)

    # -- segmentation in the RGB frame
    m_exg_rgb = mr.segment_rgb_exg(rgb)
    m_sam_rgb, score = mr.segment_rgb_sam2(rgb)
    m_hyb_rgb = m_sam_rgb & m_exg_rgb

    # -- everything to the MS frame, which is where they will be used
    #
    # TWO SETS ARE SAVED, and the distinction matters (change of the 13th round):
    #
    #   RAW        -- only the segmenter, with shadow and specular disabled.
    #                 It was the original criterion to CHOOSE a segmenter: it
    #                 isolates the algorithm from the usability filters.
    #   PRODUCTION -- what really goes into the index calculation. For ExG and
    #                 SAM2 it includes leaf-hole filling, NIR growth, erosion
    #                 and shadow/specular filters (11th and 12th rounds); for
    #                 the spectral one, its normal filters.
    #
    # Up to the 12th round only the raw ones were saved, and that is why the
    # comparison figures kept showing a version of the ExG method that was
    # no longer the one in use. With both, the isolated segmenter AND the
    # full pipeline can be seen.
    masks = {
        "spectral": seg.leaf_mask(cube, shadow_pct=0, specular_pct=100),
        "exg": mr.transfer_mask(m_exg_rgb, H, shape),
        "sam2": mr.transfer_mask(m_sam_rgb, H, shape),
        "sam2_exg": mr.transfer_mask(m_hyb_rgb, H, shape),
    }
    production = {
        "spectral": seg.leaf_mask(cube),
        "exg": mr.mask_from_rgb(folder, prefix, cube, method="exg")[0],
        "sam2": mr.mask_from_rgb(folder, prefix, cube, method="sam2")[0],
    }

    # -- the color reference also to the MS frame, to measure everything in the same place
    rgb_ms = cv2.warpPerspective(rgb, H, (shape[1], shape[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    background, leaf = color_reference(rgb_ms)
    # outside the field of view of the RGB there is no information: it counts neither for nor against
    valid = rgb_ms.sum(2) > 0

    rows = []
    for stage, mask_set in [("raw", masks), ("production", production)]:
        for name, m in mask_set.items():
            m = m & valid
            n = int(m.sum())
            rows.append({
                "plant": plant, "visit": visit, "method": name,
                "stage": stage, "px": n,
                "pct_frame": 100 * m.mean(),
                "contamination": 100 * (m & background).sum() / max(n, 1),
                "pct_safe_leaf": 100 * (m & leaf).sum() / max(n, 1),
                "recall": 100 * (m & leaf).sum() / max(int(leaf.sum()), 1),
                "inliers": n_inliers, "score_sam": score,
            })

    if save_npz:
        np.savez_compressed(
            paths.mask_npz(plant, visit),
            shape=np.array(shape),
            **{k: np.packbits(v) for k, v in masks.items()},
            **{f"prod_{k}": np.packbits(v) for k, v in production.items()},
            ref_background=np.packbits(background), ref_leaf=np.packbits(leaf),
        )
    return pd.DataFrame(rows), {**masks, **{f"prod_{k}": v for k, v in production.items()}}, rgb_ms


def load_masks(plant, visit):
    """Rereads a saved npz and unpacks the masks to boolean."""
    z = np.load(paths.mask_npz(plant, visit))
    shape = tuple(z["shape"])
    n = shape[0] * shape[1]
    return {k: np.unpackbits(z[k])[:n].astype(bool).reshape(shape)
            for k in z.files if k != "shape"}


# --------------------------------------------------------------------------
# AGGREGATES
# --------------------------------------------------------------------------

def cross_iou(df_list):
    """
    Mean IoU between each pair of methods, over all captures, in BOTH
    stages.

    Both are needed and they say different things:
      raw        compares SEGMENTERS with each other, with the
                 post-processing turned off. It is the one that served to
                 choose the method in the 5th round.
      production compares the full PIPELINES -- what really goes into the
                 index calculation.

    Reporting only the raw one gave an outdated picture: with hole filling
    and NIR growth (11th and 12th rounds) ExG and SAM2 go from IoU 0.737
    (raw) to 0.902 (production), i.e. they almost converge. That number was
    being quoted from memory and no script emitted it.

    Returns a long DataFrame: stage, method_a, method_b, iou.
    """
    rows = []
    for stage, pref in (("raw", ""), ("production", "prod_")):
        acc = {}
        for masks in df_list:
            for a in METHODS:
                for b in METHODS:
                    ka, kb = pref + a, pref + b
                    if ka not in masks or kb not in masks:
                        continue
                    i = np.logical_and(masks[ka], masks[kb]).sum()
                    u = np.logical_or(masks[ka], masks[kb]).sum()
                    acc.setdefault((a, b), []).append(i / max(u, 1))
        for (a, b), v in acc.items():
            rows.append({"stage": stage, "method_a": a, "method_b": b,
                         "iou": float(np.mean(v))})
    return pd.DataFrame(rows)


def confusion_matrix(plants=PLANTS, visits=VISITS):
    """
    Confusion matrix of each PRODUCTION mask against the HSV color
    reference, accumulated over the captures (15th round).

    The reference is three-valued, so only its two unambiguous classes take
    part -- the AMBIGUOUS ~25 % (pot, specular reflection, deep shadow)
    judges nothing, as in mask_evaluation.csv:
        TP = mask & safe leaf          FP = mask & safe background (tarp)
        FN = safe leaf outside mask    TN = safe background outside mask
    precision is the "purity" against tarp and recall the "recall" of the
    unambiguous green. For averaging an index the errors are NOT symmetric:
    a FP biases the value, a FN only shrinks the sample -- precision is the
    pertinent column, not F1.
    """
    acc = {m: np.zeros(4, np.int64) for m in ("spectral", "exg", "sam2")}
    for plant in plants:
        for visit in visits:
            z = load_masks(plant, visit)
            leaf, bg = z["ref_leaf"], z["ref_background"]
            for m in acc:
                mask = z[f"prod_{m}"]
                acc[m] += [(mask & leaf).sum(), (mask & bg).sum(),
                           (~mask & leaf).sum(), (~mask & bg).sum()]
    rows = []
    for m, (tp, fp, fn, tn) in acc.items():
        precision, recall = 100 * tp / (tp + fp), 100 * tp / (tp + fn)
        n = tp + fp + fn + tn
        accuracy = (tp + tn) / n
        p_chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        rows.append({"method": m, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "precision": precision, "recall": recall,
                     "specificity": 100 * tn / (tn + fp),
                     "F1": 2 * precision * recall / (precision + recall),
                     "accuracy": 100 * accuracy,
                     "kappa": (accuracy - p_chance) / (1 - p_chance)})
    return pd.DataFrame(rows)


def stability(df):
    """CV of the mask area across the 3 visits of the same plant."""
    g = df.groupby(["method", "plant"])["px"]
    cv = (g.std() / g.mean()).groupby("method").mean() * 100
    return cv.rename("cv_area_pct")


if __name__ == "__main__":
    only = sys.argv[1:] or None       # e.g.: python 12_...py plant_08 plant_01
    print("=" * 72)
    print("Evaluation of segmentation models  (masks only, no indices)")
    print("=" * 72)

    rows, saved, t0 = [], [], time.time()
    for plant in PLANTS:
        if only and plant not in only:
            continue
        for visit in VISITS:
            try:
                df, masks, _ = evaluate_capture(plant, visit)
            except Exception as e:
                print(f"  {plant} {visit}: ERROR -> {e}", flush=True)
                continue
            rows.append(df)
            saved.append(masks)
            r = df[df.stage == "production"].set_index("method")
            print(f"  {plant} {visit}  inliers={int(r.inliers.iloc[0]):3d}  "
                  + "  ".join(f"{m}: {r.loc[m,'pct_frame']:4.1f}% "
                              f"(tarp {r.loc[m,'contamination']:5.2f}%)"
                              for m in r.index), flush=True)

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(paths.segmentation("tables") / "mask_evaluation.csv", index=False)

    M = cross_iou(saved)
    M.to_csv(paths.segmentation("tables") / "cross_iou.csv", index=False)

    if not only:
        C = confusion_matrix()
        C.to_csv(paths.segmentation("tables") / "confusion_matrix.csv", index=False)
        print("\n--- confusion matrix of the production masks vs the HSV reference ---")
        print(C.round(3).to_string(index=False))

    n_captures = df[["plant", "visit"]].drop_duplicates().shape[0]
    print(f"\n{n_captures} captures in {time.time()-t0:.0f} s")
    for stage in ("raw", "production"):
        sub = df[df.stage == stage]
        if sub.empty:
            continue
        print(f"\n--- summary, {stage.upper()} masks (mean of the captures) ---")
        res = sub.groupby("method")[["pct_frame", "contamination",
                                     "pct_safe_leaf", "recall"]].mean()
        res = res.join(stability(sub))
        print(res.round(2).to_string())
    for stage in ("raw", "production"):
        sub = M[M.stage == stage]
        if sub.empty:
            continue
        print(f"\n--- cross IoU between methods ({stage}) ---")
        print(sub.pivot(index="method_a", columns="method_b", values="iou")
              .round(3).to_string())
