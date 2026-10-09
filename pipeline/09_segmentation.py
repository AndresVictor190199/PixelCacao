"""
09_segmentation.py
==================
Plant segmentation with interchangeable backends, to replace the part of
the mask that answers "is this plant or background".

WHY IT IS NEEDED
----------------
The current mask (`leaf_mask()` in script 02) answers that question by the
SPECTRAL route, and that is exactly where it fails: in this dataset the
background (blue tarp) gives NDVI=0.697 vs. 0.715 for healthy leaf. Three
patches had to be stacked on top -- CI_RE criterion, extra opening and
region size filter -- and even so it discards disconnected real leaf.

An object segmenter attacks the problem by the GEOMETRIC route (shape,
edge, texture), which is information INDEPENDENT of the spectral one. For a
compact plant centered on a uniform tarp, it is an easy problem.

ARCHITECTURE
------------
Object segmentation does NOT replace the whole mask: it only replaces the
background step. The self-shadow and specular reflection filters are still
needed, because they answer another question ("is this plant pixel
usable"), not the background one. The hybrid flow becomes:

    object (grabcut/sam)  ->  shadow filter  ->  specular filter

and the CI_RE criterion, the extra opening and the region size filter
disappear, since they existed only to compensate for the spectral weakness.

BACKENDS
--------
    "spectral"   the current mask of script 02 (comparison reference)
    "grabcut"    OpenCV GrabCut. No new dependencies, runs in seconds.
    "sam"        SAM / SAM2 / MobileSAM. Requires torch + weights; it is
                 activated only if they are installed (see the notes at the
                 end of the file).

Use:
    python 09_segmentation.py            compares backends on the 24 captures
    from importlib ... import segment    to use it from another script

Requirements: numpy, opencv-python (already present). SAM is optional.
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(Path(__file__).parent))
import paths


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = _import(BASE / "01_preprocessing.py", "prep")
seg = _import(BASE / "02_mask_and_indices.py", "seg")

IDX = seg.IDX


# --------------------------------------------------------------------------
# STEP 9.1 - FALSE-COLOR COMPOSITE (input of the segmenters)
# --------------------------------------------------------------------------

def false_color(cube, bands=("NIR", "RE", "R")):
    """
    Converts the 4-band cube into an 8-bit RGB image.

    Both GrabCut and SAM expect an 8-bit 3-channel image: they know nothing
    about reflectance. NIR-RE-R is used because it maximizes the
    plant/tarp contrast (vegetation comes out intense red, the blue tarp
    stays dark), which is the only thing a segmenter that works by shape
    and edge needs.

    Important: it is composed from the ALREADY CO-REGISTERED bands of the
    cube, not from the RGB camera of the M3M. That avoids having to
    register a different physical sensor -- which was the objection that
    had shelved this route.

    NaN (saturated pixels) are filled with the median of their band: it
    only affects the contour search, not the indices, which are computed
    afterwards on the intact original cube.
    """
    channels = []
    for b in bands:
        x = cube[..., IDX[b]].astype(np.float64)
        if np.isnan(x).any():
            x = np.where(np.isnan(x), np.nanmedian(x), x)
        lo, hi = np.nanpercentile(x, [2, 98])
        x = np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
        channels.append((x * 255).astype(np.uint8))
    return np.dstack(channels)


def _clean(mask, closing_px=7):
    """Closes holes, removes specks and keeps the largest connected region."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_px, closing_px))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


# --------------------------------------------------------------------------
# STEP 9.2 - BACKEND: GRABCUT
# --------------------------------------------------------------------------

def segment_grabcut(cube, margin=0.12, iterations=5, scale=4):
    """
    OpenCV GrabCut: graph cut with a rectangle as initialization.

    It fits this specific setup well because the problem is easy from the
    geometric point of view: ONE compact object, centered, on an almost
    uniform background. GrabCut models background and object as Gaussian
    mixtures in color and looks for the minimum-energy cut; with a red
    plant on a dark tarp in false color, it converges in a few iterations.

    `margin` is the fraction of the frame declared as sure background on
    each side. 0.12 is conservative: the plant never reaches the edge in
    these captures (see the crops of the maps section).

    `scale` reduces the image before segmenting and returns the mask to the
    original size. GrabCut builds a graph with one node per pixel, so its
    cost grows with the area: at full resolution (2592x1944 = 5 Mpx) it
    takes ~90 s per capture, and with scale=4 it drops to ~4 s. The loss
    of precision is +/-4 px on the contour, which is irrelevant here
    because the edge is eroded 5 px afterwards anyway (the fringe where the
    pixel mixes leaf and background is useless). Set scale=1 to work at
    full resolution.

    It requires installing nothing: OpenCV is already a dependency of the
    pipeline.

    RESULT ON THIS DATASET: IT DOES NOT WORK. It was left implemented
    because in another setup (another background) it is a reasonable
    option without dependencies, but here it must NOT be used. Three
    different initializations were tried and all three fail (checked
    visually, not only by metric):

      1. Central rectangle (GC_INIT_WITH_RECT): it puts the right half of
         the tarp inside the mask. plant_08/M1 gave 1.33 M px against 294 k
         of the spectral mask, almost all of it empty tarp.
      2. NDVI prior: even worse (2.5-3.0 M px, IoU 0.11-0.18). It was
         predictable -- the NDVI of the background is 0.697 and that of
         healthy leaf 0.715 (see Problem A), so seeding with NDVI seeds the
         error.
      3. CI_RE prior, which does separate background from leaf: it still
         fails (IoU 0.00-0.68); GrabCut expands from the seed towards the
         tarp.

    THE CAUSE is not the initialization, it is the input image. GrabCut
    models background and object as Gaussian mixtures IN COLOR. In the
    NIR-RE-R false color the tarp is reddish-brown and the plant
    red-orange: little contrast. And the illumination gradient over the
    tarp spans MORE color variation than what separates plant from tarp.
    With that, any grouping by color puts part of the tarp into the object.

    This narrows the problem down well: a segmenter that uses learned
    object and edge features is needed, not per-pixel color statistics.
    That is exactly the difference of SAM (see segment_sam below).
    """
    img = false_color(cube)
    h0, w0 = img.shape[:2]
    if scale > 1:
        img = cv2.resize(img, (w0 // scale, h0 // scale), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    rect = (int(w * margin), int(h * margin),
            int(w * (1 - 2 * margin)), int(h * (1 - 2 * margin)))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    obj = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    if scale > 1:
        obj = cv2.resize(obj, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return _clean(obj)


# --------------------------------------------------------------------------
# STEP 9.3 - BACKEND: SAM / SAM2 / MobileSAM  (optional)
# --------------------------------------------------------------------------

def _sam_available():
    return (importlib.util.find_spec("torch") is not None
            and (importlib.util.find_spec("sam2") is not None
                 or importlib.util.find_spec("segment_anything") is not None))


def segment_sam(cube, checkpoint=None, model="vit_b", points=None):
    """
    Segmentation with SAM (Meta). It is activated only if torch and the
    weights are installed; otherwise it warns and does not break the
    pipeline.

    It is given a point prompt instead of being left in automatic mode:
    with "generate all masks" you would then have to decide which of the
    dozens of regions is the plant, which is exactly the problem to avoid.
    With 1 positive point at the center of the frame and 4 negative ones in
    the corners (which are always tarp) the answer is determined.

    Note on SAM2 versus SAM1: the main improvement of SAM2 is the temporal
    memory to track an object between VIDEO frames. Here the captures are 8
    different plants photographed 3 times, not a sequence, so that
    advantage does not apply. For still images they give equivalent
    quality.
    """
    if not _sam_available():
        raise RuntimeError(
            "SAM is not installed. To enable it:\n"
            "  pip install torch torchvision\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git\n"
            "  (or 'pip install mobile-sam' for the light ~40 MB variant)\n"
            "and download the corresponding checkpoint.")

    import torch  # noqa: F401  (only to confirm it loads)
    img = false_color(cube)
    h, w = img.shape[:2]
    if points is None:
        points = np.array([[w // 2, h // 2],
                           [int(w * .04), int(h * .04)], [int(w * .96), int(h * .04)],
                           [int(w * .04), int(h * .96)], [int(w * .96), int(h * .96)]])
        labels = np.array([1, 0, 0, 0, 0])
    else:
        labels = np.array([1] * len(points))

    if importlib.util.find_spec("sam2") is not None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        predictor = SAM2ImagePredictor(build_sam2(model, checkpoint))
    else:
        from segment_anything import SamPredictor, sam_model_registry
        predictor = SamPredictor(sam_model_registry[model](checkpoint=checkpoint))

    predictor.set_image(img)
    masks, scores, _ = predictor.predict(point_coords=points,
                                         point_labels=labels,
                                         multimask_output=True)
    return _clean(masks[int(np.argmax(scores))])


# --------------------------------------------------------------------------
# STEP 9.4 - HYBRID MASK
# --------------------------------------------------------------------------

def hybrid_mask(cube, backend="grabcut", shadow_pct=15, specular_pct=99.5,
                erosion_px=5, **kw):
    """
    Final mask: segmented object + the two filters that are still needed.

    What is kept from script 02 and why:
      - SHADOW filter: self-shadowed leaf has the same spectral shape but
        less brightness, and without a panel it ends up underestimated.
        Nothing to do with separating background.
      - SPECULAR filter: the cuticle reflection is surface reflection, it
        carries no pigment information.
      - an edge EROSION, to remove the fringe where the pixel mixes leaf
        and background.

    What disappears and why:
      - CI_RE criterion, extra opening and region size filter: all three
        existed to compensate for NDVI/GNDVI not separating the tarp. With
        the object already delimited geometrically, they are superfluous --
        and with them goes the loss of disconnected real leaf documented by
        script 02.
    """
    if backend == "spectral":
        return seg.leaf_mask(cube, **kw)
    obj = segment_grabcut(cube, **kw) if backend == "grabcut" else segment_sam(cube, **kw)

    if erosion_px:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_px, erosion_px))
        obj = cv2.erode(obj.astype(np.uint8), k, iterations=1).astype(bool)

    NIR = cube[..., IDX["NIR"]]
    if obj.sum() == 0:
        raise ValueError("The object segmentation came out empty.")

    # Pixels with saturated NIR (NaN) must be removed BEFORE the
    # percentiles: a single NaN makes np.percentile return NaN and the next
    # comparison empties the whole mask. The spectral mask of script 02 did
    # not suffer from this because its vegetation criterion had already
    # discarded them. Saturated RE is not discarded -- that would worsen
    # Problem B unnecessarily, because GNDVI does not use that band.
    obj &= np.isfinite(NIR)
    if obj.sum() == 0:
        raise ValueError("No pixels with valid NIR inside the object.")

    obj &= NIR > np.nanpercentile(NIR[obj], shadow_pct)
    brightness = np.nansum(cube, axis=2)
    obj &= brightness < np.nanpercentile(brightness[obj], specular_pct)
    return obj


def compare(a, b):
    """IoU and Dice between two boolean masks."""
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return {"iou": inter / union if union else np.nan,
            "dice": 2 * inter / (a.sum() + b.sum()) if (a.sum() + b.sum()) else np.nan}


if __name__ == "__main__":
    import pandas as pd

    PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
    VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]

    print("=" * 66)
    print("Comparison of segmentation backends on the 24 captures")
    print(f"SAM available: {'yes' if _sam_available() else 'no (that backend is skipped)'}")
    print("=" * 66)

    rows = []
    for plant in PLANTS:
        for visit in VISITS:
            cube = np.load(paths.cube(plant, visit))
            indices = seg.compute_indices(cube)
            m_spec = seg.leaf_mask(cube)
            m_gc = hybrid_mask(cube, backend="grabcut")

            def med(m):
                v = indices["GNDVI"][m]
                return float(np.median(v[np.isfinite(v)]))

            c = compare(m_spec, m_gc)
            rows.append({"plant": plant, "visit": visit,
                         "px_spectral": int(m_spec.sum()), "px_grabcut": int(m_gc.sum()),
                         "area_ratio": m_gc.sum() / m_spec.sum(),
                         "iou": c["iou"], "dice": c["dice"],
                         "gndvi_spectral": med(m_spec), "gndvi_grabcut": med(m_gc)})
            print(f"  {plant} {visit}: IoU={c['iou']:.3f}  "
                  f"area x{rows[-1]['area_ratio']:.2f}  "
                  f"GNDVI {rows[-1]['gndvi_spectral']:.3f} -> {rows[-1]['gndvi_grabcut']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(paths.segmentation("tables") / "segmentation_comparison.csv", index=False)
    print(f"\nsegmentation_comparison.csv  ({len(df)} rows)")
    print(f"\n  mean IoU                   : {df.iou.mean():.3f}")
    print(f"  GrabCut / spectral area    : x{df.area_ratio.mean():.2f}")
    print(f"  mean change of GNDVI       : {(df.gndvi_grabcut - df.gndvi_spectral).mean():+.4f}")
    print(f"  correlation between methods: r={df.gndvi_spectral.corr(df.gndvi_grabcut):.3f}")
