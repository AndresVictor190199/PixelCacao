"""
19_color_severity.py
====================
INDEPENDENT, exploratory script: leaf severity by color (HSV) using ONLY
AND STRICTLY the already validated .npz masks of the framework.

It does not import any numbered pipeline script nor write anything
outside its own output folders. `paths.py` is used only to know WHERE
things are. It can be deleted without affecting the framework.

--------------------------------------------------------------------------
CORRECTION WITH RESPECT TO THE PREVIOUS VERSION
--------------------------------------------------------------------------
The previous version segmented the plant with its own ExG + Otsu on the
RGB photo and brought background/floor into the mask. That logic was
REMOVED completely: no mask is computed here (no threshold, no
morphology). The plant is defined exclusively by the chosen layer of the
.npz in `outputs/segmentation/masks/` (by default `prod_sam2`, the SAM2
PRODUCTION mask -- the same one used by scripts 20 and 21: 89.4 % recall,
~2 % background; `--layer prod_exg` gives 0.005 % tarp and 85.5 %).

--------------------------------------------------------------------------
THE REFERENCE FRAME -- why there is a registration step
--------------------------------------------------------------------------
The .npz masks are NOT in the frame of the RGB photo (5280x3956): they are
in the MULTISPECTRAL frame (2592x1944), which is where script 12 saves
them. The RGB camera and the MS module are different physical sensors,
with different fields of view (scale ~1.5-2.0, rotation of +-3 degrees,
see the ninth round in CLAUDE.md). Applying the boolean matrix directly
on the native RGB photo would crop the wrong pixels.

That is why, for each capture:
  1. the MS->RGB homography is computed with SIFT + RANSAC against the G
     band (same procedure as `11_rgb_mask.register_rgb_to_ms`, copied here
     to keep the script self-contained -- it is geometry, not
     segmentation);
  2. the RGB photo is resampled to the MS frame (`warpPerspective`), just
     as script 12 does to measure its masks;
  3. on THAT image, aligned pixel by pixel with the mask, the .npz layer is
     applied as is.
Pixels of the MS frame that fall outside the field of view of the RGB
(without color) are excluded.

EXCEPTION -- RGB-ONLY captures (Mission 4, 2026-08-04). They have no
`*_MS_G.TIF`, so no homography is possible. Script 22 generates their
`prod_sam2` with SAM2 DIRECTLY on the native photo (5280x3956), and here the
capture is detected by the absence of the G band: `register_rgb_to_ms` is
skipped and the HSV thresholds are applied on the masked native photo.
Consequences in the CSV:
  - `RGB_MS_Registration_Inliers` = "Native RGB", `Coordinate_Frame` =
    native_RGB;
  - the M4 mask has no NIR growth nor NIR shadow filter (see script 22):
    compare its severity as a trend, not to the decimal.

--------------------------------------------------------------------------
LIMITATIONS -- read before quoting a number
--------------------------------------------------------------------------
  1. MASK BIAS TOWARDS THE HEALTHY. The `prod_exg` mask is born from an
     "excess green": a tan or brown leaf has negative ExG and can end up
     OUTSIDE the mask (the NIR growth recovers part of it). In addition,
     the production shadow filter removes the darkest pixels. Both things
     push the severity DOWN: the necrotic tissue that did not get into the
     mask is not counted. For dry leaf, the colorimetry of script 16 (mask
     by hue, accepts green and senescent) is the appropriate reference.
     Another layer can be tried with `--layer prod_sam2`.
  2. HEURISTIC HSV thresholds, not calibrated against a hand-annotated
     severity scale (none exists in the project).
  3. "Necrotic" is the residual of the partition (what is neither healthy
     nor chlorosis): it includes dark or brown pixels. Strong self-shadow
     can fall here; check the maps before interpreting.
  4. It does not replace GNDVI nor enter any conclusion of the study.

--------------------------------------------------------------------------
CALCULATION
--------------------------------------------------------------------------
  Level 1 -- Total Global Severity = damaged pixels in the WHOLE mask /
    pixels of the WHOLE mask x 100. It is not an average. It is the only
    thing the figures plot.
  Each number goes through an audit (`audit_global`, `audit_bars`) that
  recomputes it from the boolean matrices; any discrepancy stops the
  script with AuditError.

CLEANUP: before processing, the script empties `color_severity/maps/`,
`tables/` and `figures/` (only those three folders) so that no results from
previous runs remain.

Use (from `pipeline/`):
    python 19_color_severity.py
    python 19_color_severity.py --layer prod_sam2
    python 19_color_severity.py --visual-only
    python 19_color_severity.py --severity-only
"""
import argparse
import glob
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths  # only to READ where the folders are

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
NPZ_FOLDER = paths.segmentation("masks")               # input, read only
NPZ_VISUAL_FOLDER = paths.OUTPUTS / "segmentation_visual"
OUTPUT_FOLDER = paths.OUTPUTS / "color_severity"
TABLES_FOLDER = OUTPUT_FOLDER / "tables"
MAPS_FOLDER = OUTPUT_FOLDER / "maps"
FIGURES_FOLDER = OUTPUT_FOLDER / "figures"

DEFAULT_LAYER = "prod_sam2"        # same mask as the baseline scripts (20, 21)

NATIVE_RGB_REGISTRATION = "Native RGB"   # value of the inliers column when there was no homography

# HSV thresholds, OpenCV convention (H in [0,179] = degrees/2; S, V in [0,255]).
# Green ~120 degrees -> H=60; yellow ~60 degrees -> H=30; brown/orange H<20.
HEALTHY_H = (35, 85)
HEALTHY_S_MIN = 50
HEALTHY_V_MIN = 40
CHLOROSIS_H = (15, 90)
CHLOROSIS_S_MIN = 20
CHLOROSIS_V_MIN = 40

COLOR_HEALTHY = (40, 160, 40)      # green
COLOR_CHLOROSIS = (235, 205, 40)   # yellow
COLOR_NECROTIC = (135, 72, 30)     # brown

BAR_COLOR = "#2a78d6"              # validated blue of the project palette
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


# ==========================================================================
# LOG OF WRITTEN FILES (for the final report)
# ==========================================================================
WRITTEN = OrderedDict()            # path -> "created" | "overwritten"
NEW_FOLDERS = []
CLEANED = OrderedDict()            # folder -> files deleted in the cleanup
AUDIT = {"checks": 0, "captures": 0, "bars": 0}

COL_GLOBAL = "Total_Global_Severity_pct"    # the ONLY column the figures plot
COL_CHANGE = "Change_vs_M1_pts"             # severity of the mission - severity of its M1


def ensure_folder(folder):
    if not folder.exists():
        NEW_FOLDERS.append(folder)
    folder.mkdir(parents=True, exist_ok=True)


def log_written(path, existed):
    WRITTEN[Path(path)] = "overwritten" if existed else "created"


def save_cv2(path, img):
    existed = path.exists()
    if not cv2.imwrite(str(path), img):
        sys.exit(f"Could not write {path}")
    log_written(path, existed)


def save_fig(fig, path, dpi, fit=False):
    """fit=True: the canvas grows to include legend and boxes placed OUTSIDE the axes."""
    existed = path.exists()
    fig.savefig(path, dpi=dpi, facecolor="white",
                **({"bbox_inches": "tight", "pad_inches": 0.2} if fit else {}))
    plt.close(fig)
    log_written(path, existed)


# ==========================================================================
# READING THE .NPZ MASKS
# ==========================================================================
def load_npz(path):
    """{layer: boolean matrix (height, width)} unpacking np.packbits."""
    z = np.load(path)
    if "shape" not in z.files:
        raise ValueError(f"{path.name} has no 'shape' key")
    height, width = (int(x) for x in z["shape"])
    n = height * width
    return {k: np.unpackbits(z[k])[:n].astype(bool).reshape(height, width)
            for k in z.files if k != "shape"}


# ==========================================================================
# PART 1 -- .npz -> PNG/TIF for visual checking
# ==========================================================================
def part1_visualize_npz():
    print("\n=== PART 1: .npz layers -> PNG/TIF ===")
    files = sorted(NPZ_FOLDER.glob("*_masks.npz"))
    if not files:
        print(f"  [warning] no .npz in {NPZ_FOLDER}, skipped")
        return
    ensure_folder(NPZ_VISUAL_FOLDER)
    for path in files:
        capture = path.stem.replace("_masks", "")
        folder = NPZ_VISUAL_FOLDER / capture
        ensure_folder(folder)
        layers = load_npz(path)
        for layer, m in layers.items():
            img = m.astype(np.uint8) * 255
            save_cv2(folder / f"{layer}.png", img)
            save_cv2(folder / f"{layer}.tif", img)
        print(f"  {capture}: {len(layers)} layers")


# ==========================================================================
# PART 2 -- color severity on the .npz mask
# ==========================================================================
def list_captures():
    """
    [(plant, visit, jpg, band_g, npz)] pairing the RGB photo with its .npz.

    band_g = None marks an RGB-ONLY capture (Mission 4): it has no
    `*_MS_G.TIF`, its .npz (script 22) is in the native RGB frame and is
    not registered.
    """
    captures = []
    for plant_folder in sorted(paths.DATA.glob("plant_*")):
        for visit_folder in sorted(plant_folder.glob("visit_*")):
            plant = plant_folder.name
            visit = visit_folder.name.replace("visit_", "")
            jpgs = sorted(glob.glob(str(visit_folder / "*_D.JPG")))
            gs = sorted(glob.glob(str(visit_folder / "*_MS_G.TIF")))
            npz = NPZ_FOLDER / f"{plant}_{visit}_masks.npz"
            missing = [n for n, ok in [("RGB photo *_D.JPG", jpgs), (npz.name, npz.exists())]
                       if not ok]
            if missing:
                print(f"  [warning] {plant}_{visit}: missing {', '.join(missing)}; skipped")
                continue
            captures.append((plant, visit, Path(jpgs[0]), Path(gs[0]) if gs else None, npz))
    return captures


def homography_scale(H):
    """Linear RGB/MS scale of the MS->RGB homography (affine part; perspective ~2e-5)."""
    return float(np.sqrt(abs(np.linalg.det(H[:2, :2]))) / abs(H[2, 2]))


def prepare_image(jpg, band_g, npz_mask):
    """
    (rgb_base, mask, registration, scale, outside) in the frame of the .npz mask.

    With a G band (M1-M3): SIFT+RANSAC homography and RGB resampled to the
    MS frame, as always. Without a G band (M4): the mask is already in the
    native RGB frame; the photo is used as is, without homography
    (registration = "Native RGB").
    """
    rgb = np.array(Image.open(jpg).convert("RGB"))
    if band_g is None:
        if rgb.shape[:2] != npz_mask.shape:
            raise ValueError(f"RGB-only capture: the mask {npz_mask.shape} is not in the native "
                             f"frame of the photo {rgb.shape[:2]} (run script 22)")
        return rgb, npz_mask, NATIVE_RGB_REGISTRATION, np.nan, 0
    H, inliers = register_rgb_to_ms(rgb, tifffile.imread(str(band_g)))
    rgb_ms = rgb_to_ms_frame(rgb, H, npz_mask.shape)
    with_color = rgb_ms.sum(2) > 0
    mask = npz_mask & with_color               # the SAME .npz matrix, without colorless pixels
    return rgb_ms, mask, inliers, homography_scale(H), int(npz_mask.sum() - mask.sum())


def register_rgb_to_ms(rgb, ms_band, min_inliers=25, nfeatures=6000):
    """
    MS -> RGB homography by SIFT + RANSAC against the G band.
    Copy of `11_rgb_mask.register_rgb_to_ms` (self-containment of the script).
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


def rgb_to_ms_frame(rgb, H, shape):
    height, width = shape
    return cv2.warpPerspective(rgb, H, (width, height),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def classify_health(hsv, mask):
    """
    Exhaustive and disjoint partition of `mask` into healthy / chlorosis /
    necrotic. Necrotic is the residual, so the three add up to the mask.
    """
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    healthy = (mask & (h >= HEALTHY_H[0]) & (h <= HEALTHY_H[1])
               & (s >= HEALTHY_S_MIN) & (v >= HEALTHY_V_MIN))
    chlorosis = (mask & ~healthy & (h >= CHLOROSIS_H[0]) & (h <= CHLOROSIS_H[1])
                 & (s >= CHLOROSIS_S_MIN) & (v >= CHLOROSIS_V_MIN))
    necrotic = mask & ~healthy & ~chlorosis
    return healthy, chlorosis, necrotic


def severity(n_damaged, n_total):
    """Severity (%) = damaged pixels (chlorosis + necrosis) / total pixels * 100."""
    return float("nan") if n_total == 0 else 100.0 * n_damaged / n_total


# ==========================================================================
# MATHEMATICAL AUDIT
# ==========================================================================
class AuditError(RuntimeError):
    pass


def verify(condition, message):
    AUDIT["checks"] += 1
    if not condition:
        raise AuditError(message)


def audit_global(mask, healthy, chlorosis, necrotic, n_damaged, n_total, sev):
    """
    Level 1. Checks, on the MATRICES (not on the counts already made), that
    the global severity comes from 100 % of the mask:
      - the 3 classes are disjoint and their union is EXACTLY the mask (no
        plant pixel is left unclassified nor counted twice);
      - the total is the count of the whole mask;
      - the severity is recomputed from scratch and matches bit for bit.
    """
    verify(not (healthy & chlorosis).any() and not (healthy & necrotic).any()
           and not (chlorosis & necrotic).any(), "overlapping classes")
    verify(np.array_equal(healthy | chlorosis | necrotic, mask),
           "the union of the classes is not the whole mask")
    verify(n_total == int(np.count_nonzero(mask)),
           "the total is not the count of the whole mask")
    damaged = (chlorosis | necrotic) & mask
    verify(n_damaged == int(np.count_nonzero(damaged)), "inconsistent count of damaged pixels")
    verify(sev == 100.0 * np.count_nonzero(damaged) / np.count_nonzero(mask),
           "global severity not reproducible from the whole mask")


def class_map(rgb, mask, healthy, chlorosis, necrotic, alpha=0.55):
    """Semi-transparent overlay of the 3 classes; dimmed background."""
    out = rgb.astype(np.float32)
    out[~mask] *= 0.30
    for cls, color in [(healthy, COLOR_HEALTHY), (chlorosis, COLOR_CHLOROSIS),
                       (necrotic, COLOR_NECROTIC)]:
        out[cls] = (1 - alpha) * out[cls] + alpha * np.array(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def bbox_of(mask, margin, shape):
    ys, xs = np.nonzero(mask)
    return (max(0, ys.min() - margin), min(shape[0], ys.max() + margin + 1),
            max(0, xs.min() - margin), min(shape[1], xs.max() + margin + 1))


def class_legend(ax, n_h, n_c, n_n, total):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=np.array(c) / 255, label=f"{t}: {100 * n / total:.2f} %")
               for c, t, n in [(COLOR_HEALTHY, "Healthy", n_h), (COLOR_CHLOROSIS, "Chlorosis", n_c),
                               (COLOR_NECROTIC, "Necrosis", n_n)]]
    # OUTSIDE the image, below the axis: it never covers the plant
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.015), borderaxespad=0,
              fontsize=9, framealpha=0.9)


def calculation_box(ax, lines, fontsize):
    """
    Calculation data OUTSIDE the image, below the axis (presentation only).
    If the axis has a legend, the box is anchored below it so as not to
    cover it.
    """
    kw = dict(ha="left", va="top", fontsize=fontsize, color="white", family="DejaVu Sans Mono",
              linespacing=1.35, annotation_clip=False,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="black", alpha=0.85, lw=0))
    leg = ax.get_legend()
    if leg is None:
        ax.annotate("\n".join(lines), xy=(0, -0.015), xycoords="axes fraction",
                    xytext=(4, -6), textcoords="offset points", **kw)
    else:
        ax.annotate("\n".join(lines), xy=(0, 0), xycoords=leg,
                    xytext=(4, -10), textcoords="offset points", **kw)


def plant_figure(capture, rgb_ms, mask, healthy, chlorosis, necrotic,
                 n_damaged, n_total, sev, path, frame="RGB registered to the MS frame"):
    """RGB cropped to the plant + class map."""
    y0, y1, x0, x1 = bbox_of(mask, 60, mask.shape)
    cmap_img = class_map(rgb_ms, mask, healthy, chlorosis, necrotic)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.8))
    axs[0].imshow(rgb_ms[y0:y1, x0:x1])
    axs[0].set_title(f"Real color ({frame})", fontsize=10, color=INK)
    axs[1].imshow(cmap_img[y0:y1, x0:x1])
    axs[1].set_title("Color classes inside the .npz mask", fontsize=10, color=INK)
    class_legend(axs[1], healthy.sum(), chlorosis.sum(), necrotic.sum(), mask.sum())
    calculation_box(axs[1], [
        f"Damaged Pixels:  {n_damaged:,}",
        f"Total Pixels:    {n_total:,}",
        f"Global Severity: {sev:.2f} %",
        f"= {n_damaged:,} / {n_total:,} × 100",
        "(100 % of the mask)",
        f"damaged = chlorosis {int(chlorosis.sum()):,}",
        f"        + necrosis  {int(necrotic.sum()):,}",
    ], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{capture} -- Total Global Severity {sev:.2f} %", fontsize=12, color=INK)
    fig.tight_layout()
    save_fig(fig, path, dpi=120, fit=True)


def process_capture(plant, visit, jpg, band_g, npz, layer):
    capture = f"{plant}_{visit}"
    layers = load_npz(npz)
    if layer not in layers:
        raise KeyError(f"layer '{layer}' is not in {npz.name} (there are: {sorted(layers)})")
    npz_mask = layers[layer]

    # rgb_ms: the photo in the frame of the mask (registered MS in M1-M3, native in M4)
    rgb_ms, mask, inliers, scale, outside = prepare_image(jpg, band_g, npz_mask)
    native = band_g is None
    frame = "native RGB, no homography" if native else "RGB registered to the MS frame"

    total = int(mask.sum())
    if total == 0:
        raise RuntimeError("empty mask after registration")

    # ---- LEVEL 1: global severity on 100 % of the mask ------------------------
    # Computed only from the whole mask: it is not an average of anything.
    hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
    healthy, chlorosis, necrotic = classify_health(hsv, mask)
    diseased = chlorosis | necrotic
    n_h, n_c, n_n = int(healthy.sum()), int(chlorosis.sum()), int(necrotic.sum())
    n_damaged = int(np.count_nonzero(diseased & mask))
    sev = severity(n_damaged, total)
    audit_global(mask, healthy, chlorosis, necrotic, n_damaged, total, sev)
    print(f"    {inliers}{'' if native else ' inliers'} | LEVEL 1: {n_damaged:,} damaged / {total:,} total = "
          f"{sev:.2f} %  (chlorosis {n_c:,} + necrosis {n_n:,})"
          + (f" | {outside} mask px without RGB color, excluded" if outside else ""))

    row = OrderedDict([
        ("Capture", capture), ("Plant", plant), ("Visit", visit),
        ("RGB_Photo", jpg.name), ("Mask_Layer_npz", layer),
        ("RGB_MS_Registration_Inliers", inliers),
        ("Coordinate_Frame", "native_RGB" if native else "MS"),
        ("RGB_per_MS_Scale", round(scale, 4) if np.isfinite(scale) else np.nan),
        ("Plant_Total_Pixels", total),
        ("Plant_Damaged_Pixels", n_damaged),
        ("Plant_Healthy_Pixels", n_h),
        ("Plant_Chlorosis_Pixels", n_c),
        ("Plant_Necrosis_Pixels", n_n),
        ("Healthy_Global_pct", round(100 * n_h / total, 2)),
        ("Chlorosis_Global_pct", round(100 * n_c / total, 2)),
        ("Necrosis_Global_pct", round(100 * n_n / total, 2)),
        (COL_GLOBAL, round(sev, 2)),
    ])
    AUDIT["captures"] += 1

    map_folder = MAPS_FOLDER / plant
    ensure_folder(map_folder)
    plant_figure(capture, rgb_ms, mask, healthy, chlorosis, necrotic,
                 n_damaged, total, sev, map_folder / f"{capture}_severity_map.png", frame)
    return row


def audit_bars(bars, rows, column):
    """
    Each drawn bar must measure EXACTLY the global severity of its capture,
    and that severity has to be reproducible from the pixels of the CSV.
    Rules out plotting an average or a local value.
    """
    verify(column == COL_GLOBAL, f"the plot uses '{column}' instead of {COL_GLOBAL}")
    for bar, (_, f) in zip(bars, rows.iterrows()):
        from_px = round(100 * f["Plant_Damaged_Pixels"] / f["Plant_Total_Pixels"], 2)
        verify(bar.get_height() == f[COL_GLOBAL] == from_px,
               f"bar of {f['Capture']} = {bar.get_height()} is not the global severity "
               f"({f[COL_GLOBAL]}, from pixels {from_px})")
        AUDIT["bars"] += 1
    verify(len(bars) == len(rows), "number of bars different from the number of captures")


def evolution_plot(df_plant, plant):
    """Global severity bars of ONE plant per visit (a single series)."""
    d = df_plant.sort_values("Visit")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(d))
    vals = d[COL_GLOBAL].to_numpy()
    bars = ax.bar(x, vals, width=0.55, color=BAR_COLOR, zorder=2)
    audit_bars(bars, d, COL_GLOBAL)
    # visual reference: the Mission 1 severity of this plant (same as script 20)
    is_m1 = (d["Mission"] == "M1").to_numpy()
    if is_m1.any():
        ax.axhline(vals[is_m1][0], color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=3)
    for xi, v, m, change in zip(x, vals, d["Mission"], d[COL_CHANGE]):
        extra = "" if m == "M1" or pd.isna(change) else f"\n({change:+.2f} pts vs M1)"
        ax.text(xi, v, f"{v:.2f} %{extra}", ha="center", va="bottom", fontsize=9.5,
                color=INK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}{' (ref.)' if m == 'M1' else ''}{' (RGB only)' if mc == 'native_RGB' else ''}"
                        f"\n{v}" for m, v, mc in zip(d["Mission"], d["Visit"], d["Coordinate_Frame"])],
                       fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("Global severity (%)", fontsize=10, color=INK_SECONDARY)
    ax.set_ylim(0, max(vals.max() * 1.3, 1))
    ax.set_title(f"Evolution of the color severity -- {plant}", fontsize=11,
                 color=INK, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK_SECONDARY, length=0)
    fig.text(0.01, 0.01, f".npz mask: {d['Mask_Layer_npz'].iloc[0]}  |  "
             "(chlorosis + necrosis) / plant area  |  dashed = M1 (reference)",
             fontsize=7.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save_fig(fig, FIGURES_FOLDER / f"Severity_Evolution_{plant}.png", dpi=140)


def general_plot(df):
    """Grouped bars: global severity of the 8 plants, one bar per visit."""
    plants = sorted(df["Plant"].unique())
    visits = sorted(df["Visit"].unique())
    # visits = ORDINAL series (time): single-hue ramp, light -> dark
    tones = ["#b7d3f6", "#5598e7", "#1c5cab", "#0d366b"][:len(visits)]
    width = 0.8 / len(visits)
    x = np.arange(len(plants))
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, (visit, tone) in enumerate(zip(visits, tones)):
        # one row per (plant, visit): the value is taken, NOT an average
        rows = [df[(df.Plant == p) & (df.Visit == visit)] for p in plants]
        verify(all(len(f) <= 1 for f in rows), "duplicated capture in the table")
        sub = pd.concat([f for f in rows if len(f)])
        positions = [x[i] + (j - (len(visits) - 1) / 2) * width
                     for i, f in enumerate(rows) if len(f)]
        rgb_only = (sub["Coordinate_Frame"] == "native_RGB").all()
        bars = ax.bar(positions, sub[COL_GLOBAL].to_numpy(), width=width * 0.92,
                      color=tone, label=f"Mission {j + 1} ({visit})"
                                        + (" -- RGB only" if rgb_only else ""), zorder=2)
        audit_bars(bars, sub, COL_GLOBAL)
    # reference: severity of the M1 of each plant, dotted over its group of bars
    for i, p in enumerate(plants):
        m1 = df[(df.Plant == p) & (df.Mission == "M1")]
        if len(m1):
            ax.hlines(m1[COL_GLOBAL].iloc[0], x[i] - 0.42, x[i] + 0.42, colors=INK_SECONDARY,
                      linewidth=1, linestyles="--", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(plants, fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("Global severity (%)", fontsize=10, color=INK_SECONDARY)
    ax.set_title("Global severity by HSV color -- all plants and visits",
                 fontsize=11, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK_SECONDARY, length=0)
    ax.legend(frameon=False, fontsize=9, ncol=len(visits), loc="upper left",
              bbox_to_anchor=(0, 1.0))
    ax.set_ylim(0, df[COL_GLOBAL].max() * 1.2)
    fig.text(0.01, 0.01, f".npz mask: {df['Mask_Layer_npz'].iloc[0]}  |  "
             "(chlorosis + necrosis) / plant area  |  dotted = M1 of each plant  |  "
             "M4 RGB only (native SAM2, no homography)  |  exploratory, HSV thresholds not calibrated",
             fontsize=7.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save_fig(fig, FIGURES_FOLDER / "severity_by_plant.png", dpi=140)


def clean_previous_outputs():
    """
    Empties maps/, tables/ and figures/ of `color_severity/` (files and
    subfolders). It touches nothing outside those three folders.
    """
    print("\n=== CLEANUP of previous results ===")
    for folder in (MAPS_FOLDER, TABLES_FOLDER, FIGURES_FOLDER):
        if not folder.exists():
            CLEANED[folder] = 0
            continue
        files = [p for p in folder.rglob("*") if p.is_file()]
        for p in files:
            p.unlink()
        for sub in sorted((p for p in folder.rglob("*") if p.is_dir()),
                          key=lambda p: len(p.parts), reverse=True):
            sub.rmdir()
        CLEANED[folder] = len(files)
        print(f"  {folder.relative_to(paths.OUTPUTS)}: {len(files)} files deleted")


def part2_severity(layer):
    clean_previous_outputs()
    print(f"\n=== PART 2: HSV color severity on the '{layer}' layer of the .npz ===")
    captures = list_captures()
    if not captures:
        sys.exit(f"No captures with RGB photo + .npz ({paths.DATA}, {NPZ_FOLDER})")
    print(f"  {len(captures)} paired captures (RGB photo <-> .npz)")
    for c in (OUTPUT_FOLDER, TABLES_FOLDER, MAPS_FOLDER, FIGURES_FOLDER):
        ensure_folder(c)

    rows = []
    for i, (plant, visit, jpg, g, npz) in enumerate(captures, 1):
        print(f"  [{i}/{len(captures)}] {plant}_{visit}  ({jpg.name} <-> {npz.name})"
              + ("  [RGB only: no homography, native frame]" if g is None else ""))
        try:
            rows.append(process_capture(plant, visit, jpg, g, npz, layer))
        except AuditError:
            raise                      # an audit failure stops everything, it is not skipped
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"    [ERROR] {e}; capture skipped")

    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values(["Plant", "Visit"]).reset_index(drop=True)
        # M1 as the starting point (comparable with scripts 20 and 21): missions
        # are numbered by date over ALL captures, so M1 is the same date for all
        # plants and a new mission is incorporated automatically as M4, M5...
        order = {v: f"M{i}" for i, v in enumerate(sorted(table["Visit"].unique()), 1)}
        table.insert(table.columns.get_loc("Visit") + 1, "Mission", table["Visit"].map(order))
        ref_m1 = table[table["Mission"] == "M1"].set_index("Plant")[COL_GLOBAL]
        table.insert(table.columns.get_loc(COL_GLOBAL) + 1, COL_CHANGE,
                     (table[COL_GLOBAL] - table["Plant"].map(ref_m1)).round(2))
        no_m1 = sorted(set(table["Plant"]) - set(ref_m1.index))
        if no_m1:
            print(f"  [warning] without Mission 1 (Change_vs_M1_pts = NaN): {', '.join(no_m1)}")
    csv_path = TABLES_FOLDER / "color_severity.csv"
    existed = csv_path.exists()
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log_written(csv_path, existed)
    # the plots are fed from the ALREADY WRITTEN CSV: what you see is what is delivered
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    print(f"\n  Master table: {len(df)} rows")

    if len(df):
        general_plot(df)
        for plant, d in df.groupby("Plant"):
            evolution_plot(d, plant)
    return df


# ==========================================================================
# FINAL REPORT
# ==========================================================================
def final_report():
    """Confirmation of the cleanup + summary of what was generated, grouped by folder."""
    print("\n" + "=" * 72)
    print("FINAL REPORT")
    print("=" * 72)

    if AUDIT["captures"]:
        print(f"\n[OK] MATHEMATICAL AUDIT PASSED: {AUDIT['checks']:,} checks, "
              "0 failures")
        print(f"  - Level 1: {AUDIT['captures']} captures -- global severity = damaged / "
              "total x 100 over 100 % of the mask (disjoint classes, union = mask)")
        print(f"  - Plots: {AUDIT['bars']} bars verified == {COL_GLOBAL} "
              "(no averages nor local values)")
        print("[OK] The map images include printed damaged pixels, "
              "total pixels and severity")

    if CLEANED:
        total = sum(CLEANED.values())
        print(f"\n[OK] Prior cleanup completed: {total} old files deleted")
        for folder, n in CLEANED.items():
            print(f"  - {folder.relative_to(paths.OUTPUTS)}/  ({n} deleted)")
    else:
        print("\n(no cleanup: Part 2 was not run)")

    def rel(p):
        return p.relative_to(paths.OUTPUTS)

    # groups by first-level folder inside color_severity / segmentation_visual
    groups = OrderedDict()
    for path, status in WRITTEN.items():
        parts = rel(path).parts
        key = Path(*parts[:2]) if parts[0] == "color_severity" else Path(parts[0])
        groups.setdefault(key, []).append((path, status))

    n_c = sum(e == "created" for e in WRITTEN.values())
    print(f"\nFiles generated: {len(WRITTEN)} ({n_c} new, "
          f"{len(WRITTEN) - n_c} overwritten)  -- root: {paths.OUTPUTS}")
    for key, files in groups.items():
        subfolders = sorted({r.parent for r, _ in files})
        print(f"\n  * {key}/  -- {len(files)} files"
              + (f" in {len(subfolders)} subfolders" if len(subfolders) > 1 else ""))
        if len(files) <= 10:
            for r, status in files:
                print(f"      - {r.name}  [{status}]")
        else:
            for sub in subfolders:
                names = [r.name for r, _ in files if r.parent == sub]
                print(f"      - {rel(sub)}/  ({len(names)}: {names[0]} ... {names[-1]})")


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="HSV color severity using strictly the .npz masks of the framework.")
    ap.add_argument("--layer", default=DEFAULT_LAYER,
                    help=f".npz layer that defines the plant (default {DEFAULT_LAYER}; "
                         "others: prod_exg, exg, sam2, prod_spectral...)")
    ap.add_argument("--visual-only", action="store_true", help="only Part 1 (npz -> png/tif)")
    ap.add_argument("--severity-only", action="store_true", help="only Part 2 (severity)")
    args = ap.parse_args()

    if not args.severity_only:
        part1_visualize_npz()
    if not args.visual_only:
        part2_severity(args.layer)
    final_report()


if __name__ == "__main__":
    main()
