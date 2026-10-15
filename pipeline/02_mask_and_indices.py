"""
02_mask_and_indices.py
======================
From the reflectance cube (output of script 01):
    1. Isolates the pixels that are HEALTHY, LIT LEAF
       (discards background, self-shadow and specular reflections)
    2. Computes the vegetation indices computable with the Mavic 3M
    3. Extracts an aggregated value per region of interest (= per sampled leaf)

This is the step with the greatest impact on the quality of the final fit.
A single background pixel mixed into the ROI drags the index.

Requirements: numpy, opencv-python, scikit-image, matplotlib
"""

from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_otsu

BANDS = ["G", "R", "RE", "NIR"]
IDX = {b: i for i, b in enumerate(BANDS)}


# --------------------------------------------------------------------------
# STEP 2.0 - DIAGNOSTIC: PLASTIC BACKGROUND VS REAL LEAF
# --------------------------------------------------------------------------

def roi_reflectance_diagnostic(cube, roi, indices=None, label=""):
    """
    Prints reflectance and index statistics inside a hand-marked ROI.
    Useful for answering a concrete question: "does the blue plastic of the
    background behave like vegetation in NDVI/GNDVI?"

    How to use it: mark with cv2.selectROI (or by hand, looking at the
    image) a rectangle that is ONLY blue plastic, without any leaf inside,
    and run this. Repeat with a healthy-leaf ROI. Compare the two results
    side by side -- if the NDVI and GNDVI of the plastic stay clearly below
    those of the leaf, the double criterion of leaf_mask() already solves
    the problem and nothing else is needed. If the plastic gets
    suspiciously close to the leaf values, gndvi_min must be raised
    manually for THIS capture session.

    Parameters
    ----------
    cube    : the reflectance cube (H, W, 4) of one capture
    roi     : (x, y, w, h) of the area to inspect
    indices : dict from compute_indices(cube), or None to compute it here
    label   : free text to identify the ROI in the print (e.g.
              "blue plastic" or "healthy leaf plant 3")
    """
    if indices is None:
        indices = compute_indices(cube)
    x, y, w, h = roi
    print(f"--- {label or 'ROI'} ({x},{y},{w},{h}), {w*h} pixels ---")
    for band in BANDS:
        v = cube[y:y + h, x:x + w, IDX[band]]
        pct_nan = 100 * np.isnan(v).sum() / v.size
        v_ok = v[np.isfinite(v)]
        if v_ok.size == 0:
            print(f"  reflectance {band:3s}: ALL NaN/saturated ({pct_nan:.1f}%)")
            continue
        print(f"  reflectance {band:3s}: median={np.median(v_ok):.4f}  "
              f"range=[{v_ok.min():.4f}, {v_ok.max():.4f}]  "
              f"NaN/saturated={pct_nan:.1f}%")
    for index_name in ["NDVI", "GNDVI", "CI_RE", "CI_green"]:
        v = indices[index_name][y:y + h, x:x + w]
        pct_nan = 100 * np.isnan(v).sum() / v.size
        v_ok = v[np.isfinite(v)]
        if v_ok.size == 0:
            print(f"  {index_name:10s}: ALL NaN/saturated ({pct_nan:.1f}%)")
            continue
        print(f"  {index_name:10s}: median={np.median(v_ok):.4f}  "
              f"NaN/saturated={pct_nan:.1f}%")


# --------------------------------------------------------------------------
# STEP 2.1 - INDICES
# --------------------------------------------------------------------------

def compute_indices(cube, eps=1e-6):
    """
    Computes the indices computable with the 4 bands of the Mavic 3M.

    NOTE ON THE RED EDGE: the RE band of the M3M is centered at 730 nm,
    not at 705-717 nm as in MicaSense. It is higher up the slope of the red
    edge, close to the NIR shoulder, so the dynamic range of CI_RE is
    smaller. The coefficients published in the literature are NOT
    transferable.

    MCARI and TCARI/OSAVI are NOT included: they require a band at 700 nm
    that this sensor does not have.
    """
    G   = cube[..., IDX["G"]]
    R   = cube[..., IDX["R"]]
    RE  = cube[..., IDX["RE"]]
    NIR = cube[..., IDX["NIR"]]

    return {
        # --- simple ratio family: almost linear against chlorophyll ---
        "CI_RE":    NIR / (RE + eps) - 1.0,
        "CI_green": NIR / (G + eps) - 1.0,

        # --- normalized family: bounded, saturates earlier ---
        "NDRE":  (NIR - RE) / (NIR + RE + eps),
        "GNDVI": (NIR - G)  / (NIR + G + eps),
        "NDVI":  (NIR - R)  / (NIR + R + eps),   # only for the mask

        # --- additional ratios, useful as extra predictors ---
        "CVI":     NIR * R / (G ** 2 + eps),
        "RE_R":    RE / (R + eps),
        "MSR_RE":  (NIR / (RE + eps) - 1) / (np.sqrt(NIR / (RE + eps)) + 1),
    }


# --------------------------------------------------------------------------
# STEP 2.2 - VALID LEAF MASK
# --------------------------------------------------------------------------

def leaf_mask(cube, ndvi_min=None, gndvi_min=None, ci_re_max=None,
              shadow_pct=15, specular_pct=99.5, closing_px=5, area_min_px=500,
              area_prop_min=0.12, extra_erosion=2):
    """
    Returns a boolean mask with the usable pixels.

    Five chained filters:

    1. VEGETATION (triple criterion). NDVI alone is not enough when the
       background is colored plastic -- a BLUE object absorbs red (low
       rho_R) just like a healthy leaf, and many plastics reflect quite a
       lot in NIR because of surface structure, not pigment. That
       combination can give an NDVI that Otsu classifies as "vegetation"
       without being so.
       It is ALSO required to pass the GNDVI threshold (green-NIR contrast).
       BUT in this dataset not even that is enough:
       roi_reflectance_diagnostic() on real captures (plant_01, sunny
       Mission 1 and cloudy Mission 3) gave background NDVI and GNDVI
       PRACTICALLY EQUAL to those of healthy leaf (Mission 1: NDVI
       background=0.697 vs leaf=0.715; GNDVI background=0.530 vs
       leaf=0.526). It is not a threshold problem -- the two populations
       overlap in both indices, raising gndvi_min does not fix it.
       What did separate them was CI_RE = NIR/RE - 1 (Mission 1:
       background=4.38 vs leaf=0.26 -- a 17x difference), although weaker
       in Mission 3 (background=4.19 vs leaf=3.39), probably because the
       background has a very low absolute reflectance (close to the noise
       floor of the sensor, ~0.0003-0.002) and ratio-type indices become
       noisy there.
       It is added as a third criterion (automatic Otsu threshold, same as
       NDVI/GNDVI): a pixel is accepted if CI_RE < ci_re_max. Pixels with
       saturated RE (NaN, see SATURATION_THRESHOLD in script 01) are NOT
       excluded by this criterion -- saturation is a problem of the RE
       band, not evidence that the pixel is background, and excluding them
       here would worsen Problem B (leaf loss) instead of fixing A.
       PARTIAL VALIDATION: this was calibrated with only 2 captures from 2
       different missions (see CLAUDE.md); check the *_CI_RE.png maps
       after running the full batch to confirm it is not eating real leaf
       in other captures/missions.

    2. SELF-SHADOW. Self-shadowed leaf pixels have the same spectral SHAPE
       but much less brightness. Since the panel calibrates the irradiance
       of the lit part, the shadow ends up underestimated. The lower
       percentile of NIR within the vegetation is discarded.

    3. SPECULAR. Cuticle reflections: they are surface reflection that does
       not go through the mesophyll, i.e. it does NOT contain pigment
       information. They appear as simultaneous high brightness in all
       bands, which lowers NDVI. The upper percentile of the band sum is
       discarded.

    4. MORPHOLOGY + RELATIVE SIZE. Closing + opening to remove loose
       pixels and, above all, the leaf-edge fringe where there is spectral
       mixing with the background (the worst contaminant in short-distance
       images). After that, `connectedComponentsWithStats()` on what
       survives: the plant forms a dominant contiguous blob; the
       background that leaks through criterion (1) (confirmed with real
       numbers via test_full_diagnostic.py on plant_06 and plant_08,
       Mission 3 -- see CLAUDE.md) appears as much smaller islands
       DISCONNECTED from the plant, typically near the edges of the frame.
       Any blob smaller than `area_min_px` IN ABSOLUTE VALUE OR smaller
       than `area_prop_min` of the largest blob of the capture (12% by
       default) is discarded -- the latter is relative to each capture so
       as not to penalize small plants. BEFORE this an extra opening
       (erosion + dilation, `extra_erosion` iterations) is applied to cut
       background islands joined to the plant blob by a thin thread of
       pixels -- a real case found in plant_01_2026-07-14 that the area
       filter alone does not detect, because the thread makes it count as
       a single large blob.

       KNOWN LIMITATION, without a clean fix yet: this filter also
       discards real leaf lobes that ended up disconnected from the main
       blob (because of shadow between leaf layers, holes in the erosion,
       or simply because the lower leaf is only visible from above in
       fragments). Two alternatives were tried before accepting this:
       (a) lowering `area_prop_min` further -- not possible: the largest
           confirmed leaked background (plant_06, Mission 3) measured 9.3%
           of the main blob, so any threshold below that reopens
           Problem A.
       (b) rectangular crop per plant before the spectral mask -- does not
           work cleanly either: it was tried with margins of 150 to 400 px
           around the already detected area, and in all cases the known
           leaked background of plant_06 fell PARTIALLY or TOTALLY inside
           the rectangle (it is geometrically close to where there is also
           real leaf, not far like the rest of the background) -- a small
           margin does not rescue real leaf, a large one does not exclude
           the background.
       `area_prop_min=0.12` (the safe minimum against the confirmed
       background, lowered from 0.15) was chosen as a compromise. Impact
       measured on the 24 captures: it loses 5-23% of the mask pixels
       (typically 10-20%), and lowers the GNDVI median by 0.00-0.03
       (always in the same direction -- the discarded material tends to
       have slightly HIGHER GNDVI than what survives, consistent with much
       of what is discarded being real leaf, not background). The effect
       is small compared to the difference between plants (total range
       ~0.11) but it is real and systematic -- documented in CLAUDE.md.
    """
    G   = cube[..., IDX["G"]]
    R   = cube[..., IDX["R"]]
    RE  = cube[..., IDX["RE"]]
    NIR = cube[..., IDX["NIR"]]
    ndvi = (NIR - R) / (NIR + R + 1e-6)
    ndvi = np.nan_to_num(ndvi, nan=-1.0)
    gndvi = (NIR - G) / (NIR + G + 1e-6)
    gndvi = np.nan_to_num(gndvi, nan=-1.0)
    ci_re = NIR / (RE + 1e-6) - 1.0

    # (1) vegetation -- triple criterion NDVI AND GNDVI AND (low CI_RE OR saturated RE)
    if ndvi_min is None:
        finite = ndvi[np.isfinite(ndvi)]
        ndvi_min = threshold_otsu(finite)
        print(f"  automatic NDVI threshold (Otsu) = {ndvi_min:.3f}")
    if gndvi_min is None:
        finite_g = gndvi[np.isfinite(gndvi)]
        gndvi_min = threshold_otsu(finite_g)
        print(f"  automatic GNDVI threshold (Otsu) = {gndvi_min:.3f}")
    if ci_re_max is None:
        finite_ci = ci_re[np.isfinite(ci_re)]
        # clip to percentile 1-99: RE values close to the noise floor
        # (very dark background) can push CI_RE to the hundreds and ruin
        # the histogram that Otsu uses to find the cut.
        lo, hi = np.percentile(finite_ci, [1, 99])
        ci_re_max = threshold_otsu(np.clip(finite_ci, lo, hi))
        print(f"  automatic CI_RE threshold (Otsu) = {ci_re_max:.3f}")

    ci_re_criterion = np.isnan(ci_re) | (ci_re < ci_re_max)
    veg = (ndvi > ndvi_min) & (gndvi > gndvi_min) & ci_re_criterion

    # (2) self-shadow
    if veg.sum() == 0:
        raise ValueError("The vegetation mask came out empty.")
    shadow_cut = np.percentile(NIR[veg], shadow_pct)
    veg &= NIR > shadow_cut

    # (3) specular reflection
    brightness = np.nansum(cube, axis=2)
    specular_cut = np.percentile(brightness[veg], specular_pct)
    veg &= brightness < specular_cut

    # (4) morphology: eroding is key to kill the edge fringe
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_px, closing_px))
    m = cv2.morphologyEx(veg.astype(np.uint8), cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.erode(m, k, iterations=2)          # pulls back the leaf edge

    # extra opening: sometimes a background island stays joined to the
    # plant blob by a thin "thread" of pixels (confirmed in
    # plant_01_2026-07-14: a background line at the top of the frame
    # connected this way to the main blob -- it survived the size filter
    # below because, being joined by the thread, it counts as part of a
    # single large blob). Morphological reconstruction does NOT work for
    # this -- if the thread is still present in the mask, reconstructing by
    # geodesic dilation refills it entirely as soon as it touches a seed,
    # no matter how thin it is (tested and confirmed with a synthetic
    # case). What does cut the thread is a stronger OPENING (erode N times
    # and dilate N times again with the same kernel): the thread
    # disappears in the erosion and, unlike the reconstruction, the later
    # dilation does not recover it because no pixel of the thread is left
    # standing to grow from. It slightly shrinks the real leaf edge (~1-2%,
    # verified in synthetic tests) but that is acceptable compared with
    # letting background through.
    if extra_erosion > 0:
        m = cv2.erode(m, k, iterations=extra_erosion)
        m = cv2.dilate(m, k, iterations=extra_erosion)

    # discards small specks and background islands disconnected from the
    # plant: minimum absolute area AND area relative to the largest blob
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    area_max = int(areas.max()) if areas.size else 0
    area_cut = max(area_min_px, area_prop_min * area_max)
    print(f"  largest blob = {area_max:,} px  ->  size cut = "
          f"{area_cut:,.0f} px ({area_prop_min:.0%} of the largest, or "
          f"{area_min_px} px, whichever is greater)")
    output = np.zeros_like(m, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= area_cut:
            output |= (labels == i)

    print(f"  valid pixels: {output.sum():,} "
          f"({100 * output.sum() / output.size:.1f} % of the frame)")
    return output


# --------------------------------------------------------------------------
# STEP 2.3 - EXTRACTION PER ROI
# --------------------------------------------------------------------------

def mark_rois(cube, n_rois):
    """
    Marks by hand the leaves you sent to the laboratory.

    CRITICAL: the ROI must cover EXACTLY the same area from which you took
    the leaf disc. Chlorophyll varies within the same leaf (higher near the
    midrib, lower at the apex). If you measure the index in one place and
    extract the disc in another, that error goes straight into the fit and
    there is no way to recover it afterwards.

    Practical suggestion: mark the disc with a permanent marker BEFORE the
    capture; that way you see it in the RGB image and know exactly where to
    crop.
    """
    NIR = cube[..., IDX["NIR"]]
    vis = (NIR - np.nanmin(NIR)) / (np.nanmax(NIR) - np.nanmin(NIR) + 1e-9)
    vis = (vis * 255).astype(np.uint8)
    rois = cv2.selectROIs("Mark each sampled leaf, ENTER after each one",
                          vis, showCrosshair=True)
    cv2.destroyAllWindows()
    if len(rois) != n_rois:
        print(f"  WARNING: you marked {len(rois)} ROIs and expected {n_rois}")
    return rois


def aggregate_roi(indices, mask, roi, min_pixels=200):
    """
    Summarizes an ROI into one value per index.

    The MEDIAN is used, not the mean: it is robust against the few
    anomalous pixels that survive the masking (edges, residual
    reflections).

    It also returns n_pixels and the robust deviation (MAD), which serve
    as a quality-control criterion: an ROI with high MAD indicates
    heterogeneity or contamination and should be discarded from the fit.
    """
    x, y, w, h = roi
    sub_mask = mask[y:y + h, x:x + w]
    n = int(sub_mask.sum())
    if n < min_pixels:
        return None

    row = {"n_pixels": n}
    for name, index_map in indices.items():
        v = index_map[y:y + h, x:x + w][sub_mask]
        v = v[np.isfinite(v)]
        row[name] = float(np.median(v))
        row[f"{name}_mad"] = float(np.median(np.abs(v - np.median(v))))
    return row


# --------------------------------------------------------------------------
# STEP 2.4 - ORCHESTRATOR
# --------------------------------------------------------------------------

def process_cube(npy_path, leaf_ids):
    """
    Returns a list of dicts, one per sampled leaf, ready to concatenate
    into a DataFrame and join with the laboratory data.
    """
    cube = np.load(str(npy_path))
    print(f"\n{Path(npy_path).name}")
    indices = compute_indices(cube)
    mask = leaf_mask(cube)
    rois = mark_rois(cube, len(leaf_ids))

    rows = []
    for leaf_id, roi in zip(leaf_ids, rois):
        row = aggregate_roi(indices, mask, roi)
        if row is None:
            print(f"  {leaf_id}: discarded (too few valid pixels)")
            continue
        row["leaf_id"] = leaf_id
        row["capture"] = Path(npy_path).stem
        rows.append(row)
        print(f"  {leaf_id}: CI_RE = {row['CI_RE']:.3f} "
              f"(n={row['n_pixels']}, MAD={row['CI_RE_mad']:.3f})")
    return rows


if __name__ == "__main__":
    # import pandas as pd
    # rows = []
    # rows += process_cube("cubes/capture_0012.npy", ["H001", "H002", "H003"])
    # rows += process_cube("cubes/capture_0013.npy", ["H004", "H005"])
    # pd.DataFrame(rows).to_csv("indices_per_leaf.csv", index=False)
    pass
