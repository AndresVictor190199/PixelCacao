"""
11_rgb_mask.py
==============
Segments the plant on the RGB photo and transfers the mask to the
multispectral cube. It solves Problem A by a route completely different
from the spectral one.

WHY THIS ROUTE WORKS
--------------------
Problem A exists because in the MS bands the background (blue tarp) is
almost indistinguishable from leaf: NDVI 0.697 vs 0.715. In the RGB photo,
on the other hand, the tarp is saturated blue and the leaf green: the
separation is trivial. The difficulty was never in the segmentation
algorithm but in the image it was given (see 09_segmentation.py, where
GrabCut fails on the MS false color for lack of contrast).

THE STEP THAT IS NEEDED: REGISTRATION
-------------------------------------
The RGB camera and the multispectral module are DIFFERENT PHYSICAL sensors
of the Mavic 3M, each with its own optical center and field of view. They
are NOT co-registered from the factory:

    RGB : 5280 x 3956 px, wide field of view
    MS  : 2592 x 1944 px, narrower field (central crop of the RGB)

Measured on these captures, the MS frame covers approx. 84 % of the RGB
width and the scale between both is ~1.63 (not 2.04, which would be the
pixel ratio: that naive count fails because the fields of view are
different).

The registration is estimated with SIFT + RANSAC between the RGB photo and
the G band (the spectrally closest to the green channel of the RGB). It is
validated by number of inliers, not assumed.

WHICH SEGMENTER TO USE
----------------------
    "exg"   (default) excess green index on the RGB, Otsu threshold. No
            dependencies, ~1 s per capture.
    "sam2"  Meta's SAM 2 with a box prompt. Requires torch + checkpoint.

It was checked empirically on these images that ExG gives a BETTER mask for
this purpose, even though SAM2 works well (score 0.89-0.98). The reason is
not that SAM2 fails: it answers another question. SAM2 segments THE PLANT
OBJECT, so it fills the gaps between leaves -- and those gaps contain pot,
soil and shadow, not leaf. ExG follows the edge of each leaf, which is what
is needed to average leaf indices. SAM2 would be the right option if what
you wanted to measure were canopy area or growth.

Requirements: numpy, opencv, scikit-image, Pillow, tifffile.
Optional SAM2: torch + sam2 + checkpoint in models/.
"""

import glob
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image
from skimage.filters import threshold_otsu

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import paths

MODELS = paths.MODELS


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _import(BASE / "01_preprocessing.py", "prep")
seg = _import(BASE / "02_mask_and_indices.py", "seg")


# --------------------------------------------------------------------------
# STEP 11.1 - SEGMENTATION ON RGB
# --------------------------------------------------------------------------

def excess_green(rgb):
    """
    Normalized ExG: (2G - R - B) / (R + G + B).

    It is high on vegetation and NEGATIVE on the blue tarp (because B
    dominates), so the two populations end up on opposite sides of zero.
    Measured on these captures: leaf p99 = +0.82, tarp p05 = -0.07. That
    separation is the one that does not exist in the MS bands.
    """
    f = rgb.astype(np.float32) + 1e-6
    return (2 * f[:, :, 1] - f[:, :, 0] - f[:, :, 2]) / f.sum(2)


def segment_rgb_exg(rgb, closing_px=9, area_min_px=3000):
    """
    Plant mask on the RGB: Otsu on ExG + removal of specks.

    It does NOT keep the largest connected region, on purpose. That version
    was tried and it reproduces exactly the defect of the spectral mask of
    script 02: in captures where the canopy looks more fragmented (leaves
    separated by shadow), the "largest region" is a single cluster of
    leaves and the rest of the plant is thrown away. Measured: plant_03/M2
    dropped to 1.6 % of the frame against 9.0 % in M1, a factor of 6 that
    does not correspond to any real change of the plant.

    Here that filter is not needed because ExG already separates the tarp
    reliably (leaf +0.82 vs tarp -0.07): the only thing to remove is loose
    specks, and for that an absolute minimum area is enough. `area_min_px`
    refers to the RGB resolution (5280x3956), where 3000 px is a negligible
    fraction of the frame but larger than any speck.
    """
    exg = excess_green(rgb)
    m = (exg > threshold_otsu(exg)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_px, closing_px))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    output = np.zeros_like(m, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= area_min_px:
            output |= (lab == i)
    return output


def fill_leaf_holes(mask, rgb, max_background_frac=0.02):
    """
    Fills the holes ENCLOSED by the mask that do not contain tarp.

    Why it is needed: ExG follows the edge of each leaf, but leaves holes
    INSIDE the leaves -- veins, point reflections, small shadows -- that
    are real leaf and were left out of the average. Measured: recovering
    them raises the recall of unambiguous green from 66.4 % to 71.1 %.

    Why it filters BY COLOR and not by area, which would be the obvious
    choice: there are two kinds of enclosed hole and only one is leaf.
      - vein / reflection / self-shadow -> it is leaf, it must be filled
      - gap between two crossing leaves -> it is TARP, filling it
        reintroduces exactly the background the whole RGB route exists to
        avoid
    An area threshold does not separate them: there are small tarp gaps
    and large veins. Color does -- the hole is filled only if less than
    `max_background_frac` of its pixels is tarp blue.

    Measured on the 24 captures, against an equivalent area cut:
        by area (<=2000 px) : recall 70.2 %, tarp 0.138 % (max 0.298)
        by color (this one) : recall 71.1 %, tarp 0.006 % (max 0.020)
    Better in both columns at once, it is not a trade-off.

    NOTE: this is NOT what SAM2 does. SAM2 fills ALL the interior of the
    plant object, tarp gaps included (3.8 % background). Here each hole is
    judged separately and the one that is tarp is left out.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    tarp = (hsv[..., 0] >= 100) & (hsv[..., 0] <= 135) & (hsv[..., 1] > 50)

    inv = (~mask).astype(np.uint8)
    n, labels = cv2.connectedComponents(inv, connectivity=4)
    # the component that touches the frame border is the exterior, not a hole
    on_border = set(np.unique(np.concatenate([labels[0], labels[-1],
                                              labels[:, 0], labels[:, -1]])))
    fillable = [i for i in range(1, n)
                if i not in on_border and tarp[labels == i].mean() <= max_background_frac]
    return (mask | np.isin(labels, fillable)) if fillable else mask


def grow_by_nir(mask, nir, rgb_ms, k=4.5, iterations=25):
    """
    Extends the mask towards neighbors that are bright in NIR and are NOT
    background.

    THIS STEP USES INFORMATION THE RGB DOES NOT HAVE. Everything before it
    in the RGB route decides with visible color, and by construction it
    cannot see leaf that the RGB photo does not perceive as green -- leaf
    in self-shadow, dark leaf, leaf at the edge of the canopy. NIR does see
    it: vegetation is very reflective at 860 nm regardless of how it looks
    in green.

    WHY BOTH VETOES ARE NEEDED. NIR alone is not enough: the blue tarp is
    also bright in NIR (that is why a global Otsu on NIR marks 37-56 % of
    the frame as leaf in Mission 1). Measured growing without veto: 25 % of
    what it adds is tarp, and the mask ends up with 6.9 % background. With
    the tarp veto alone, the pot leaks in (12 % of what is added). With both
    vetoes -- blue tarp and gray/brown pot, both from the registered RGB --
    the growth can only advance over what no sensor calls background.

    It is REGIONAL growth, not a global threshold: it only advances from
    pixels already confirmed as leaf, so a patch of bright tarp far from the
    plant never gets in even if it passes the NIR threshold.

    Measured on the 24 captures (k=4.5, with the shadow filter applied
    AFTERWARDS, see mask_from_rgb):
        recall of unambiguous green      71.1 % -> 85.5 %
        background inside the mask       0.669 % -> 0.540 %  (DROPS)
        purity                           98.8 % -> 95.3 %
    Recall rises and background drops at the same time. The 3.5 points of
    purity that are lost are pixels that are neither unambiguous green NOR
    background: dark leaf and leaf edge, which is exactly what this step
    aims to recover.

    `k` controls how much the NIR threshold is relaxed with respect to the
    median of the already confirmed leaf (median - k*MAD). The growth
    saturates by itself towards k=8 because of the veto and connectivity;
    k=4.5 is the conservative point.
    """
    v = nir[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return mask
    median = np.median(v)
    mad = np.median(np.abs(v - median)) + 1e-9

    hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    tarp = (H >= 100) & (H <= 135) & (S > 50)
    pot = ((S < 50) & (V < 110)) | ((H < 25) & (S > 50))

    candidate = (np.nan_to_num(nir, nan=-np.inf) > median - k * mad) & ~(tarp | pot)

    kernel = np.ones((3, 3), np.uint8)
    output = mask.copy()
    for _ in range(iterations):
        new = output | (cv2.dilate(output.astype(np.uint8), kernel, 1).astype(bool) & candidate)
        if new.sum() == output.sum():
            break
        output = new
    return output


def adaptive_shadow_filter(mask, nir, k=2.5):
    """
    Discards genuinely shaded leaf, instead of a fixed percentile.

    The original filter cut `NIR > percentile 15` -- by construction it
    throws away 15 % of the mask ALWAYS, whether there is shadow or not. In
    an even capture that is perfectly good leaf discarded by definition,
    and it was the largest single loss of the pipeline (11 points of
    recall).

    Here the cut is absolute with respect to the leaf population itself:
    median - k*MAD on NIR. MAD is used and not standard deviation because
    the NIR distribution inside the leaf has a tail (reflections), and the
    SD gets inflated by them. If the capture has no shadow, it removes
    almost nothing.

    Measured: it raises recall from 62.7 % to 66.4 % with 0.00 % tarp
    included -- it is a gain without a downside.
    """
    v = nir[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return mask
    median = np.median(v)
    mad = np.median(np.abs(v - median)) + 1e-9
    return mask & (np.nan_to_num(nir, nan=-np.inf) > median - k * mad)


_SAM2_PREDICTOR = None


def sam2_predictor(checkpoint=None, config="configs/sam2.1/sam2.1_hiera_b+.yaml"):
    """
    Builds the SAM2 predictor once per PROCESS and reuses it.

    Rebuilding the network (reading 324 MB of weights) in each capture
    dominates the time of a batch of 24 without adding anything -- it is
    cached at module level, not per call. The torch/sam2 imports stay
    INSIDE this function on purpose: that way no script that only uses
    "spectral" or "exg" needs to have torch installed.
    """
    global _SAM2_PREDICTOR
    if _SAM2_PREDICTOR is None:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        if checkpoint is None:
            checkpoint = str(MODELS / "sam2.1_hiera_base_plus.pt")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _SAM2_PREDICTOR = SAM2ImagePredictor(build_sam2(config, checkpoint, device=dev))
    return _SAM2_PREDICTOR


def segment_rgb_sam2(rgb, checkpoint=None, config="configs/sam2.1/sam2.1_hiera_b+.yaml"):
    """
    SAM 2 with a BOX prompt, derived from the ExG prior.

    Box only, no points: it was tried with 24 spread positive points plus 8
    negative ones and the result was worse (score 0.27, fragmented mask).
    With the box alone the scores rise to 0.89-0.98. Too many prompts on an
    object with a complicated edge get in each other's way.

    Returns the plant object WITH the gaps between leaves filled -- see the
    header note on why that is not what is wanted here. Measured in the
    comparison of script 12: 3.8% tarp contamination on average (it fills
    pot/soil/shadow), against ~0% for the ExG route -- see
    mask_evaluation.csv before using this to compute indices.
    """
    prior = segment_rgb_exg(rgb)
    x, y, w, h = cv2.boundingRect(prior.astype(np.uint8))

    pred = sam2_predictor(checkpoint, config)
    pred.set_image(rgb)
    m, score, _ = pred.predict(box=np.array([[x, y, x + w, y + h]]),
                               multimask_output=False)
    return m[0].astype(bool), float(score[0])


# --------------------------------------------------------------------------
# STEP 11.2 - RGB -> MS REGISTRATION
# --------------------------------------------------------------------------

def register_rgb_to_ms(rgb, ms_band, min_inliers=25, nfeatures=6000):
    """
    Homography that takes coordinates from the MS frame to the RGB frame.

    SIFT is used because the scale between both cameras is unknown a
    priori and different from the pixel ratio: methods like ECC, which
    start from the identity, do not converge (it was tried: ECC = 0.02,
    i.e. nothing).

    The grayscale RGB is matched against the G band, which is the
    spectrally closest one. The histogram of both is equalized so that the
    difference in radiometric response between sensors does not dominate
    the descriptor.

    Returns (H, n_inliers). H maps MS -> RGB, which is the useful
    direction: to bring the mask from the RGB to the MS frame,
    warpPerspective is applied with WARP_INVERSE_MAP.
    """
    def n8(x):
        lo, hi = np.percentile(x, [2, 98])
        return (np.clip((x - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)

    a = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    b = cv2.equalizeHist(n8(ms_band.astype(np.float64)))

    sift = cv2.SIFT_create(nfeatures=nfeatures)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None:
        raise RuntimeError("SIFT found no descriptors")

    pairs = cv2.BFMatcher().knnMatch(db, da, k=2)
    good = [x for x, y in pairs if x.distance < 0.75 * y.distance]
    if len(good) < min_inliers:
        raise RuntimeError(f"only {len(good)} correspondences after the ratio test")

    src = np.float32([kb[x.queryIdx].pt for x in good]).reshape(-1, 1, 2)
    dst = np.float32([ka[x.trainIdx].pt for x in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    if H is None or n_inl < min_inliers:
        raise RuntimeError(f"poor registration: {n_inl} inliers")
    return H, n_inl


def transfer_mask(rgb_mask, H, ms_shape):
    """Brings the mask from the RGB frame to the MS frame with the inverse homography."""
    h, w = ms_shape
    m = cv2.warpPerspective(rgb_mask.astype(np.uint8), H, (w, h),
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return m.astype(bool)


# --------------------------------------------------------------------------
# STEP 11.3 - FULL MASK
# --------------------------------------------------------------------------

def mask_from_rgb(folder, prefix, cube, method="exg",
                  specular_pct=99.5, erosion_px=7,
                  fill_holes=True, adaptive_shadow=True,
                  nir_growth=True, k_nir=4.5,
                  k_mad=2.5, shadow_pct=15):
    """
    Valid leaf mask in the MS frame, starting from the RGB.

    The self-shadow and specular reflection filters of script 02 are kept,
    because they answer a question different from the background one:
    which leaf pixel is USABLE. What disappears is all the scaffolding that
    existed only to separate tarp from leaf -- CI_RE criterion, extra
    opening and region size filter -- and with it, the loss of disconnected
    real leaf that filter caused.

    RECALL -- why the two new parameters (tenth round). Where the leaf that
    the mask left out came from was measured, step by step, against the
    unambiguous green of the RGB:

        transferred ExG ................... 84.8 %
        + erosion 7 px .................... 74.1 %   (-10.7 pts)
        + shadow by fixed percentile p15 .. 63.0 %   (-11.0 pts)
        + specular p99.5 .................. 62.7 %   ( -0.3 pts)

    Two of those losses were avoidable without letting background in:
      `adaptive_shadow=True` replaces the fixed percentile by median-k*MAD
        -> 62.7 % to 66.4 %, with 0.00 % tarp (see adaptive_shadow_filter)
      `fill_holes=True` recovers veins and reflections enclosed by leaf,
        discarding by color the gaps that are tarp
        -> 66.4 % to 71.1 %, with 0.006 % tarp (see fill_leaf_holes)
      `nir_growth=True` extends the mask with the NIR band, which sees leaf
        that the RGB does not call green (self-shadow, dark leaf, canopy
        edge), vetoing tarp and pot
        -> 71.1 % to 85.5 %, and the background DROPS from 0.669 % to 0.540 %
           (see grow_by_nir)

    The erosion was NOT touched: correcting the measured residual shift and
    lowering it to 3 px was tried, and it brings in 4.95 % tarp without
    gaining recall. The 7 px stay.

    To reproduce the behavior prior to the tenth round:
        mask_from_rgb(..., fill_holes=False, adaptive_shadow=False,
                      nir_growth=False)

    Returns (mask, info) with the registration control metrics.
    """
    folder = Path(folder)
    jpgs = sorted(glob.glob(str(folder / "*_D.JPG")))
    if not jpgs:
        raise FileNotFoundError(f"no RGB photo (*_D.JPG) in {folder}")
    rgb = np.array(Image.open(jpgs[0]).convert("RGB"))
    band_g = tifffile.imread(str(folder / f"{prefix}_G.TIF"))

    if method == "sam2":
        m_rgb, score = segment_rgb_sam2(rgb)
    else:
        m_rgb, score = segment_rgb_exg(rgb), np.nan

    # filled in the RGB frame, where the color is available to judge each hole
    if fill_holes:
        m_rgb = fill_leaf_holes(m_rgb, rgb)

    H, n_inl = register_rgb_to_ms(rgb, band_g)
    m = transfer_mask(m_rgb, H, cube.shape[:2])

    if erosion_px:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_px, erosion_px))
        m = cv2.erode(m.astype(np.uint8), k, iterations=1).astype(bool)

    NIR = cube[..., seg.IDX["NIR"]]
    m &= np.isfinite(NIR)          # saturation NaN: they break the percentiles
    if m.sum() == 0:
        raise ValueError("empty mask after transfer")

    # IMPORTANT ORDER: grow BEFORE filtering shadow. If it is done the other
    # way round, the growth brings back pixels that the shadow filter had
    # already discarded as dark, and the filter loses its point. This way,
    # first ALL the leaf is found and then the radiometrically unusable part
    # is discarded.
    if nir_growth:
        rgb_ms = cv2.warpPerspective(rgb, H, (cube.shape[1], cube.shape[0]),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        m = grow_by_nir(m, NIR, rgb_ms, k_nir) & np.isfinite(NIR)

    m = (adaptive_shadow_filter(m, NIR, k_mad) if adaptive_shadow
         else m & (NIR > np.nanpercentile(NIR[m], shadow_pct)))
    brightness = np.nansum(cube, axis=2)
    m &= brightness < np.nanpercentile(brightness[m], specular_pct)

    return m, {"px_rgb": int(m_rgb.sum()), "px_ms": int(m.sum()),
               "inliers": n_inl, "score_sam": score,
               "pct_frame": 100 * m.mean()}


if __name__ == "__main__":
    import pandas as pd

    PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
    VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]
    DATA = paths.DATA

    print("=" * 68)
    print("Mask from RGB with transfer to the multispectral frame")
    print("=" * 68)

    rows = []
    for plant in PLANTS:
        for visit in VISITS:
            folder = DATA / plant / f"visit_{visit}"
            cube = np.load(paths.cube(plant, visit))
            prefix = sorted(glob.glob(str(folder / "*_MS_NIR.TIF")))[0]
            prefix = Path(prefix).name.replace("_NIR.TIF", "")
            try:
                m, info = mask_from_rgb(folder, prefix, cube)
            except Exception as e:
                print(f"  {plant} {visit}: ERROR -> {e}")
                continue
            m_spec = seg.leaf_mask(cube)
            indices = seg.compute_indices(cube)

            def med(mask):
                v = indices["GNDVI"][mask]
                v = v[np.isfinite(v)]
                return float(np.median(v)) if v.size else np.nan

            inter = np.logical_and(m, m_spec).sum()
            union = np.logical_or(m, m_spec).sum()
            rows.append({"plant": plant, "visit": visit,
                         "inliers": info["inliers"],
                         "px_rgb": info["px_ms"], "px_spectral": int(m_spec.sum()),
                         "area_ratio": info["px_ms"] / m_spec.sum(),
                         "iou": inter / union,
                         "gndvi_rgb": med(m), "gndvi_spectral": med(m_spec)})
            print(f"  {plant} {visit}: inliers={info['inliers']:3d}  "
                  f"IoU={rows[-1]['iou']:.3f}  area x{rows[-1]['area_ratio']:.2f}  "
                  f"GNDVI {rows[-1]['gndvi_spectral']:.3f} -> {rows[-1]['gndvi_rgb']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(paths.segmentation("tables") / "rgb_mask_comparison.csv", index=False)
    print(f"\nrgb_mask_comparison.csv ({len(df)} rows)")
    print(f"  registration inliers  : min {df.inliers.min()}, median {int(df.inliers.median())}")
    print(f"  mean IoU with the spectral mask : {df.iou.mean():.3f}")
    print(f"  RGB / spectral area             : x{df.area_ratio.mean():.2f}")
    print(f"  mean change of GNDVI            : {(df.gndvi_rgb - df.gndvi_spectral).mean():+.4f}")
    print(f"  correlation between methods     : r={df.gndvi_rgb.corr(df.gndvi_spectral):.3f}")
