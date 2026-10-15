"""
test_full_diagnostic.py
=======================
Point diagnostic on ONE capture: saturation per band + plastic-vs-leaf
comparison. It answers at once Problem A (background leaking into the
vegetation mask) and Problem B (leaf loss due to saturation in RE)
described in CLAUDE.md, with real numbers instead of guesses.

There is no ROI-marking GUI in this flow (cv2.selectROI opens an
interactive window that cannot be operated from here), so the use is in TWO
passes:

  PASS 1 -- reconnaissance. Leave ROI_BACKGROUND and ROI_LEAF as None below
    and run the script. It generates:
      - saturation stats per band (raw DN, same as test_saturation.py)
      - the automatic mask of leaf_mask() (Otsu thresholds, % valid)
      - <capture>_grid.png in outputs/diagnostics/: NIR-RE-R false color
        with a labeled pixel grid, to read by eye the coordinates of a
        rectangle of ONLY background and one of ONLY healthy leaf.

  PASS 2 -- comparison. With the coordinates read from the grid, fill in
    ROI_BACKGROUND=(x,y,w,h) and ROI_LEAF=(x,y,w,h) below and run again. It
    calls roi_reflectance_diagnostic() (script 02) on each ROI and prints
    NDVI/GNDVI/CI_RE side by side -- those numbers are the ones that tell
    whether the double criterion of leaf_mask() is already enough or the
    threshold has to be raised by hand.

The capture is given on the command line (default plant_01 2026-07-14):
    python test_full_diagnostic.py plant_03 2026-07-20
ROI_BACKGROUND and ROI_LEAF are set in the final section.
"""

import importlib.util
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASE = Path(__file__).parent
prep = _import(BASE / "01_preprocessing.py", "prep")
seg = _import(BASE / "02_mask_and_indices.py", "seg")
batch = _import(BASE / "05_batch_indices.py", "batch")


# --------------------------------------------------------------------------
# STEP A - SATURATION PER BAND (raw DN, before any correction)
# --------------------------------------------------------------------------

def saturation_report(folder, prefix):
    """
    Same as test_saturation.py, but also reporting what fraction falls
    INSIDE the central region (60%) that align_to_reference() uses to
    compute the homography -- saturation in the margin does not affect the
    co-registration, saturation in the center does.
    """
    print("--- Saturation per band (raw DN, full frame) ---")
    for band in prep.BANDS:
        path = folder / f"{prefix}_{band}.TIF"
        img = tifffile.imread(str(path))
        saturated = img >= prep.SATURATION_THRESHOLD
        pct = 100 * saturated.sum() / img.size

        h, w = img.shape
        m = 0.20
        center = saturated[int(h * m):int(h * (1 - m)), int(w * m):int(w * (1 - m))]
        pct_center = 100 * center.sum() / center.size

        print(f"  {band:3s}: max={int(img.max()):6d}  "
              f"p99.9={np.percentile(img, 99.9):8.0f}  "
              f"saturated={saturated.sum():8d} ({pct:.2f}% full frame, "
              f"{pct_center:.2f}% in the central 60%)")


# --------------------------------------------------------------------------
# STEP B - PREVIEW WITH GRID (to read ROIs by eye, without GUI)
# --------------------------------------------------------------------------

def save_grid_preview(cube, output_path, step=200):
    """
    NIR-RE-R false color (healthy vegetation comes out intense red/orange,
    most non-vegetation backgrounds come out dull) with a pixel grid
    labeled every `step` px, so that a rectangle (x, y, w, h) of ONLY
    background and one of ONLY leaf can be read by eye without opening an
    interactive window.
    """
    def normalize(x):
        lo, hi = np.nanpercentile(x, [2, 98])
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    r = normalize(cube[..., prep.BANDS.index("NIR")])
    g = normalize(cube[..., prep.BANDS.index("RE")])
    b = normalize(cube[..., prep.BANDS.index("R")])
    rgb = np.nan_to_num(np.dstack([r, g, b]), nan=0.0)

    h, w = cube.shape[:2]
    fig, ax = plt.subplots(figsize=(w / 120, h / 120), dpi=120)
    ax.imshow(rgb)
    ax.set_xticks(np.arange(0, w, step))
    ax.set_yticks(np.arange(0, h, step))
    ax.set_xticklabels(np.arange(0, w, step), fontsize=6, color="yellow")
    ax.set_yticklabels(np.arange(0, h, step), fontsize=6, color="yellow")
    ax.grid(color="yellow", linewidth=0.4, alpha=0.6)
    ax.tick_params(colors="yellow")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    print(f"  saved: {output_path}  (NIR-RE-R false color, {w}x{h} px, "
          f"grid every {step} px)")


# --------------------------------------------------------------------------
# STEP C - ORCHESTRATOR
# --------------------------------------------------------------------------

def capture_diagnostic(capture_folder, roi_background=None, roi_leaf=None,
                       output_folder=None):
    capture_folder = Path(capture_folder)
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import paths
    output_folder = Path(output_folder) if output_folder else paths.diagnostics()
    output_folder.mkdir(parents=True, exist_ok=True)

    prefix = batch.find_prefix(capture_folder)
    name = f"{capture_folder.parent.name}_{capture_folder.name.replace('visit_', '')}"
    print(f"\n{'=' * 60}\n{name}  ({prefix})\n{'=' * 60}")

    saturation_report(capture_folder, prefix)

    print("\n--- Co-registration + pseudo-reflectance (no_panel mode) ---")
    cube = prep.process_capture(capture_folder, prefix, mode="no_panel")

    print("\n--- Automatic mask (triple Otsu criterion NDVI+GNDVI+CI_RE) ---")
    indices = seg.compute_indices(cube)
    mask = seg.leaf_mask(cube)

    save_grid_preview(cube, output_folder / f"{name}_grid.png")

    mask_path = output_folder / f"{name}_mask.png"
    vis_mask = np.where(mask, 1.0, np.nan)
    nir_background = np.nan_to_num(cube[..., prep.BANDS.index("NIR")], nan=0.0)
    fig, ax = plt.subplots(figsize=(cube.shape[1] / 200, cube.shape[0] / 200), dpi=100)
    ax.imshow(nir_background, cmap="gray",
              vmin=0, vmax=np.percentile(nir_background, 99))
    ax.imshow(vis_mask, cmap="autumn", alpha=0.6, vmin=0, vmax=1)
    ax.set_title(f"leaf_mask() -- {name}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(mask_path)
    plt.close(fig)
    print(f"  saved: {mask_path}  (mask in yellow over the raw NIR band)")

    print("\n--- Connected components of the mask (blobs, area >= 2000 px) ---")
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    for i in order:
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 2000:
            break
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w0, h0 = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        blob = labels == i
        ci_re_blob = indices["CI_RE"][blob]
        ci_re_blob = ci_re_blob[np.isfinite(ci_re_blob)]
        ndvi_blob = indices["NDVI"][blob]
        ndvi_blob = ndvi_blob[np.isfinite(ndvi_blob)]
        gndvi_blob = indices["GNDVI"][blob]
        gndvi_blob = gndvi_blob[np.isfinite(gndvi_blob)]
        median_ci = np.median(ci_re_blob) if ci_re_blob.size else float("nan")
        median_ndvi = np.median(ndvi_blob) if ndvi_blob.size else float("nan")
        median_gndvi = np.median(gndvi_blob) if gndvi_blob.size else float("nan")
        print(f"  blob at ({x0},{y0},{w0},{h0}), area={area:,} px  "
              f"NDVI={median_ndvi:.3f}  GNDVI={median_gndvi:.3f}  "
              f"CI_RE={median_ci:.3f} (n={ci_re_blob.size})")

    if roi_background is not None:
        print()
        seg.roi_reflectance_diagnostic(
            cube, roi_background, indices, label="BACKGROUND (suspected plastic)")
    if roi_leaf is not None:
        print()
        seg.roi_reflectance_diagnostic(
            cube, roi_leaf, indices, label="HEALTHY leaf")

    if roi_background is None or roi_leaf is None:
        print(f"\n(ROI_BACKGROUND / ROI_LEAF not defined yet -- open "
              f"'{output_folder / (name + '_grid.png')}', read the "
              "coordinates and fill in the variables at the end of the script "
              "for the comparison pass.)")

    return cube, indices, mask


if __name__ == "__main__":
    # ==========================================================
    # One capture at a time:  python test_full_diagnostic.py plant_01 2026-07-14
    # ==========================================================
    import sys
    sys.path.insert(0, str(BASE))
    import paths
    PLANT = sys.argv[1] if len(sys.argv) > 1 else "plant_01"
    VISIT = sys.argv[2] if len(sys.argv) > 2 else "2026-07-14"
    CAPTURE_FOLDER = paths.DATA / PLANT / f"visit_{VISIT}"

    # Pass 1: leave this as None, run, and read the coordinates from the
    # grid.png saved in outputs/diagnostics/. Pass 2: fill in (x, y, w, h).
    ROI_BACKGROUND = None
    ROI_LEAF = None

    capture_diagnostic(CAPTURE_FOLDER, roi_background=ROI_BACKGROUND, roi_leaf=ROI_LEAF)
