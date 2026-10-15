"""
21_gndvi_baseline_severity.py
=============================
INDEPENDENT, exploratory script: leaf severity by GNDVI with an
INDIVIDUAL BASELINE threshold PER PLANT = median of the GNDVI of its
Mission 1.

It neither imports nor modifies any numbered script (19 and 20 intact); the
mask/geometry functions are copied. `paths.py` is used only to know WHERE
things are. Everything it writes stays inside
`outputs/gndvi_baseline_severity_m1/`.

--------------------------------------------------------------------------
WHERE THE GNDVI COMES FROM -- the cube, not the raw TIFFs
--------------------------------------------------------------------------
The .npz masks are in the frame of the pseudo-reflectance CUBE
(`outputs/cubes/<capture>_cube.npy`, 2592x1944x4, bands G, R, RE, NIR),
which script 01 builds by co-registering G, R and RE against NIR (ECC +
homography). That is why here the GNDVI is computed with the G and NIR
bands OF THE CUBE: the mask fits pixel by pixel, without any homography in
the calculation.

The raw TIFFs `_MS_G.TIF` / `_MS_NIR.TIF` do NOT work for this, measured on
plant_03 M1: (1) G is shifted ~31 px with respect to NIR (dx -23, dy -20;
parallax between lenses at 2-3 m, see CLAUDE.md), so the mask does not fall
on the same pixel in both bands; (2) they are DN without subtracting the
black level (3200) nor normalizing gain/exposure/irradiance, which are
different in each band. Result: GNDVI median 0.147 with the TIFFs against
0.458 with the cube, which is the published value of the project
(`sam2/tables/master_indices`).

The RGB photo is registered to the MS frame (SIFT + RANSAC against the G
band, literal copy of 19) ONLY for the background of the figures; it does
not enter any number.

--------------------------------------------------------------------------
METHOD
--------------------------------------------------------------------------
  GNDVI_Baseline_Threshold[plant] = median of the GNDVI of the mask pixels
    of Mission 1 of THAT plant.
  Damaged pixel = GNDVI < GNDVI_Baseline_Threshold of its plant.
  Level 1 -- Global Severity = damaged / valid pixels of the mask x 100.
  Valid pixels = mask == True and finite GNDVI (a saturated band is NaN in
  the cube; G and NIR almost never saturate, <0.02 %).

--------------------------------------------------------------------------
LIMITATIONS -- read before quoting a number
--------------------------------------------------------------------------
  1. THE M1 SEVERITY IS ~50 % BY DEFINITION. If the threshold is the median
     of M1, half of the M1 pixels fall below it, whether the plant is
     healthy or not. It does not measure absolute damage: what is
     interpretable is the CHANGE with respect to M1
     (`L1_Change_vs_M1_pts`). Rising to 60 % in M3 means that the GNDVI
     distribution shifted down, not that 60 % of the leaf is sick.
  2. The GNDVI spread WITHIN a photo (SD ~0.11) is as large as the whole
     range between plants (CLAUDE.md, advanced statistics): near the
     threshold, the class of a pixel is sensitive to noise.
  3. Between missions the illumination changes (diffuse in M1, more direct
     in M2-M3) and there is no calibration panel. With the SAM2 mask, 40 %
     of the GNDVI variance is from the mission (CLAUDE.md, 14th round): a
     shift of the whole plant between M1 and M2 can be light, not
     chlorophyll.
  4. `prod_sam2` brings in ~2 % background (pot, soil, tarp).
     `--layer prod_exg` gives ~0 % background.
  5. It does not replace GNDVI_median nor enter any conclusion of the study.
  6. Mission 4 (2026-08-04) is SKIPPED: it only has an RGB photo (script
     22), without NIR there is no GNDVI. The plots end up with 3 bars
     (M1-M3).

--------------------------------------------------------------------------
OUTPUT ARCHITECTURE (2026-09-28)
--------------------------------------------------------------------------
  * CONSTANT N PER GROUP (2026-10-01): every evaluated mask of the same
    group has EXACTLY the same number of valid pixels (mask and finite
    GNDVI), N = the smallest OF THAT GROUP (`target_n_per_group()`; or
    `--n-pixels`, common to both). It used to be the smallest of the run.
    It is achieved by RAREFACTION (uniform subsampling without
    replacement, see `rarefy()`), applied when preparing each capture and
    BEFORE the threshold and the severities: the M1 threshold is the
    median of its N pixels, so "M1 = 50 % by definition" still holds.
  * GROUPS: mask_01-05 = "Nacional", mask_06-08 = "CCN51". Every output
    (folders, CSV, general plots) is separated by group.
  * NAMING: the data folders are called `plant_XX`; everything the script
    produces says `mask_XX`. Only the lookups in master_indices (an input)
    go back to the name `plant_XX`.
  * The combined table is called
    `gndvi_baseline_severity_comparison_masks.csv`.
  * Isolated QUARTERING (2026-10-01):
    `tables/<group>/quartering_evolution_<group>.csv` (metadata +
    quartering columns) and `figures/<group>/quartering/
    Quartering_Evolution_mask_XX.png` (Q1-Q4 per mission + dotted mean).

Use (from `pipeline/`):
    python 21_gndvi_baseline_severity.py
    python 21_gndvi_baseline_severity.py --layer prod_exg
    python 21_gndvi_baseline_severity.py --n-pixels 350000
"""
import argparse
import glob
import sys
import zlib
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
from matplotlib.patches import Patch

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths  # only to READ where the folders are

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
NPZ_FOLDER = paths.OUTPUTS / "segmentation" / "masks"          # input, read only
OUTPUT_FOLDER = paths.OUTPUTS / "gndvi_baseline_severity_m1"
MAPS_FOLDER = OUTPUT_FOLDER / "maps"
QUARTERING_FOLDER = OUTPUT_FOLDER / "quartering"
TABLES_FOLDER = OUTPUT_FOLDER / "tables"
FIGURES_FOLDER = OUTPUT_FOLDER / "figures"

DEFAULT_LAYER = "prod_sam2"
METHOD_OF_LAYER = {"prod_sam2": "sam2", "prod_exg": "exg", "prod_spectral": "spectral"}
CUBE_BANDS = ("G", "R", "RE", "NIR")          # order of the cube (02_mask_and_indices.BANDS)
IG, INIR = CUBE_BANDS.index("G"), CUBE_BANDS.index("NIR")

COLOR_HEALTHY = (40, 170, 60)       # green
COLOR_DAMAGED = (215, 48, 39)       # red
MISSION_TONES = ["#86b6ef", "#2a78d6", "#104281", "#0d366b"]   # ordinal ramp (time)
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"

COL_THRESHOLD = "GNDVI_Baseline_Threshold_M1_Median"
COL_GLOBAL = "L1_Global_Severity_pct"    # the ONLY column the figures plot

# biological groups by mask number (experimental design, CLAUDE.md)
GROUPS = OrderedDict([("Nacional", range(1, 6)), ("CCN51", range(6, 9))])
RAREFACTION_SEED = 20260928      # + crc32 of the capture: reproducible and different per capture

WRITTEN = OrderedDict()
CLEANED = OrderedDict()
AUDIT = {"checks": 0, "captures": 0, "quarterings": 0, "bars": 0, "rarefactions": 0}


# ==========================================================================
# NAMING AND GROUPS
# ==========================================================================
def mask_id(plant):
    """'plant_03' (data folder) -> 'mask_03' (everything that is produced)."""
    if not plant.startswith("plant_"):
        raise ValueError(f"unexpected data folder: {plant}")
    return "mask_" + plant[len("plant_"):]


def data_capture(capture):
    """'mask_03_2026-07-06' -> 'plant_03_2026-07-06': only to look up in the inputs."""
    return "plant_" + capture[len("mask_"):]


# CRC32 of the capture-ID prefix used before the project was translated to
# English. Chaining it (zlib.crc32(suffix, prefix_crc)) gives exactly the
# CRC32 of the full pre-translation ID, so the rarefaction seed -- and with it
# the sampled pixels and every severity -- stays bit-for-bit identical to the
# results reported before the translation.
SEED_PREFIX_CRC32 = 66348411


def capture_seed_crc(capture):
    """'mask_03_2026-07-06' -> per-capture CRC32 that offsets RAREFACTION_SEED."""
    return zlib.crc32(capture[len("mask_"):].encode(), SEED_PREFIX_CRC32)


def group_of(mask_id_):
    n = int(mask_id_.split("_")[1])
    for group, numbers in GROUPS.items():
        if n in numbers:
            return group
    raise ValueError(f"{mask_id_}: number outside the groups {dict(GROUPS)}")


def mask_number(mask_id_):
    return int(mask_id_.split("_")[1])


def taxonomic_key(mask_id_):
    """STRICT presentation order: first Nacional, then CCN51; inside, 01 -> 08."""
    return list(GROUPS).index(group_of(mask_id_)), mask_number(mask_id_)


def sort_taxonomic(df, extra=()):
    """
    Rows in order Nacional -> CCN51 and mask_01 -> mask_08 (`Group` as a
    pd.Categorical with the order of GROUPS), and then by the `extra`
    columns (Visit / Mission). It only reorders rows: it touches no value.
    """
    d = df.copy()
    d["Group"] = pd.Categorical(d["Group"], categories=list(GROUPS), ordered=True)
    verify(not d["Group"].isna().any(), "group outside GROUPS when sorting")
    d["_n"] = d["Mask"].map(mask_number)
    d = d.sort_values(["Group", "_n", *extra], kind="stable").drop(columns="_n")
    d["Group"] = d["Group"].astype(str)
    return d.reset_index(drop=True)


# ==========================================================================
# SCALING OF MASKS TO A CONSTANT N PIXELS -- RAREFACTION
# ==========================================================================
def rarefy(valid, n_target, capture):
    """
    Sub-mask with EXACTLY `n_target` pixels, chosen at random, WITHOUT
    replacement and with the same probability (N / A) among the A valid
    pixels. Fixed seed per capture: the run is reproducible.

    WHY RAREFACTION AND NOT RESIZING THE CUBE:
      - Resizing (bilinear/bicubic) invents mixed pixels at every leaf and
        lesion edge: reflectances that are neither leaf nor background,
        whose GNDVI falls on the wrong side of the threshold. Nearest
        neighbor does not invent them, but it duplicates or discards pixels
        non-uniformly (aliasing).
      - A rescaling never gives an EXACT area: it would have to be
        completed by eroding or dilating the edge, i.e. changing the shape
        of the leaf.
    Rarefaction (the standard in ecology for comparing samples at equal
    sampling effort) does not create, modify or move any pixel nor any
    GNDVI value: it only decides which ones count. Since each pixel enters
    with the same probability, each leaf and each lesion contributes in
    proportion to its area (the topology is preserved in expectation), the
    severity is an UNBIASED estimator of that of the full mask and its
    (hypergeometric) error is < 0.08 pts with N ~4e5.

    The seed is RAREFACTION_SEED + `capture_seed_crc(capture)`, so the
    sample is identical to the one of earlier runs.
    """
    idx = np.flatnonzero(valid)
    if n_target > idx.size:
        raise ValueError(f"{capture}: {n_target:,} px requested and there are {idx.size:,} valid; "
                         "pixels are not invented")
    rng = np.random.default_rng(RAREFACTION_SEED + capture_seed_crc(capture))
    chosen = rng.choice(idx, size=n_target, replace=False)
    out = np.zeros(valid.size, bool)
    out[chosen] = True
    out = out.reshape(valid.shape)
    verify(int(np.count_nonzero(out)) == n_target and not (out & ~valid).any(),
           f"{capture}: the rarefaction did not give {n_target} px inside the valid mask")
    AUDIT["rarefactions"] += 1
    return out


def target_n_per_group(full, capture_group, n_manual=None):
    """
    INDEPENDENT rarefaction N per biological group (2026-10-01): the
    smallest valid mask of EACH group, not of the whole run. The Nacional
    masks used to drop to the N of the smallest CCN51; now each group keeps
    all the pixels its own minimum mask allows. Severities are comparable
    WITHIN a group (same N); between groups they already were as a
    proportion, only the sample size changes. `n_manual` (--n-pixels)
    applies to both groups and must fit in both.
    """
    n_group = OrderedDict()
    for group in GROUPS:
        captures_g = [t for t in full if capture_group[t] == group]
        if not captures_g:
            continue
        t_min = min(captures_g, key=full.get)
        t_max = max(captures_g, key=full.get)
        n = n_manual or full[t_min]
        if n > full[t_min]:
            sys.exit(f"--n-pixels {n:,} exceeds the smallest valid mask of group {group} "
                     f"({t_min}: {full[t_min]:,} px); rarefaction does not invent pixels")
        n_group[group] = n
        print(f"  n_target_{group} = {n:,} px  | smallest of the group: {t_min} "
              f"({full[t_min]:,} px) | largest: {t_max} ({full[t_max]:,} px)")
    return n_group


# ==========================================================================
# I/O
# ==========================================================================
def save_fig(fig, path, dpi, fit=False):
    """fit=True: the canvas grows to include legend and boxes placed OUTSIDE the axes."""
    fig.savefig(path, dpi=dpi, facecolor="white",
                **({"bbox_inches": "tight", "pad_inches": 0.2} if fit else {}))
    plt.close(fig)
    WRITTEN[Path(path)] = True


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")
    WRITTEN[Path(path)] = True


def clean_previous_outputs():
    """Empties maps/, quartering/, tables/ and figures/ of gndvi_baseline_severity_m1/."""
    print("\n=== CLEANUP of previous results ===")
    for folder in (MAPS_FOLDER, QUARTERING_FOLDER, TABLES_FOLDER, FIGURES_FOLDER):
        n = 0
        locked = []
        if folder.exists():
            for p in [p for p in folder.rglob("*") if p.is_file()]:
                try:
                    p.unlink()
                    n += 1
                except PermissionError:      # open in a viewer (network drive): it warns
                    locked.append(p.name)
            for sub in sorted((p for p in folder.rglob("*") if p.is_dir()),
                              key=lambda p: len(p.parts), reverse=True):
                if not any(sub.iterdir()):
                    sub.rmdir()
        folder.mkdir(parents=True, exist_ok=True)
        CLEANED[folder] = n
        print(f"  {folder.relative_to(paths.OUTPUTS)}/: {n} files deleted")
        if locked:
            print(f"    [WARNING] could not be deleted (open in another program): "
                  f"{', '.join(locked)} -- they remain as OLD leftovers, not from this run")


def load_npz(path):
    """{layer: boolean matrix (height, width)} unpacking np.packbits."""
    z = np.load(path)
    if "shape" not in z.files:
        raise ValueError(f"{path.name} has no 'shape' key")
    height, width = (int(x) for x in z["shape"])
    n = height * width
    return {k: np.unpackbits(z[k])[:n].astype(bool).reshape(height, width)
            for k in z.files if k != "shape"}


def list_captures():
    """[(plant, visit, jpg, band_g, npz, cube)] with everything needed present."""
    captures, no_nir = [], []
    for plant_folder in sorted(paths.DATA.glob("plant_*")):
        for visit_folder in sorted(plant_folder.glob("visit_*")):
            plant = plant_folder.name
            visit = visit_folder.name.replace("visit_", "")
            jpgs = sorted(glob.glob(str(visit_folder / "*_D.JPG")))
            gs = sorted(glob.glob(str(visit_folder / "*_MS_G.TIF")))
            # RGB-ONLY capture (Mission 4, script 22): without NIR there is no
            # GNDVI; it is ignored before any other check and does not enter
            # the M1..Mn numbering
            if not glob.glob(str(visit_folder / "*_MS_NIR.TIF")):
                no_nir.append(f"{plant}_{visit}")
                continue
            npz = NPZ_FOLDER / f"{plant}_{visit}_masks.npz"
            cube = paths.CUBES / f"{plant}_{visit}_cube.npy"
            missing = [n for n, ok in [("RGB photo", jpgs), ("G band", gs), (npz.name, npz.exists()),
                                       (cube.name, cube.exists())] if not ok]
            if missing:
                print(f"  [warning] {plant}_{visit}: missing {', '.join(missing)}; skipped")
                continue
            captures.append((plant, visit, Path(jpgs[0]), Path(gs[0]), npz, cube))
    if no_nir:
        print("[WARNING] Mission 4 skipped: it has no NIR band for GNDVI")
        print(f"        ({len(no_nir)} RGB-only captures: {', '.join(no_nir)})")
    return captures


# ==========================================================================
# GNDVI -- on the cube, in the same frame as the mask
# ==========================================================================
def gndvi_from_cube(cube_path, mask_shape):
    """GNDVI = (NIR - G) / (NIR + G) with the co-registered bands of the cube."""
    cube = np.load(cube_path, mmap_mode="r")
    if cube.shape[:2] != tuple(mask_shape):
        raise ValueError(f"cube {cube.shape[:2]} and mask {tuple(mask_shape)} do not match")
    g = np.asarray(cube[..., IG], np.float64)
    nir = np.asarray(cube[..., INIR], np.float64)
    den = nir + g
    with np.errstate(divide="ignore", invalid="ignore"):
        gndvi = np.where(den != 0, (nir - g) / den, np.nan)
    return gndvi


# ==========================================================================
# GEOMETRY -- ONLY for the background of the figures (literal copy of script 19)
# ==========================================================================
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


def rgb_background(jpg, band_g, shape):
    """RGB in the MS frame only for drawing; if the registration fails, gray background."""
    try:
        rgb = np.array(Image.open(jpg).convert("RGB"))
        H, inliers = register_rgb_to_ms(rgb, tifffile.imread(str(band_g)))
        return rgb_to_ms_frame(rgb, H, shape), inliers
    except RuntimeError as e:
        print(f"    [warning] RGB registration for the background failed ({e}); gray background")
        return np.full((*shape, 3), 90, np.uint8), 0


# ==========================================================================
# AUDIT
# ==========================================================================
class AuditError(RuntimeError):
    pass


def verify(condition, message):
    AUDIT["checks"] += 1
    if not condition:
        raise AuditError(message)


def severity(n_damaged, n_total):
    return float("nan") if n_total == 0 else 100.0 * n_damaged / n_total


def audit_global(valid, damaged, gndvi, threshold, n_dam, n_tot, sev):
    verify(not (damaged & ~valid).any(), "there are damaged pixels outside the valid mask")
    verify(np.array_equal(damaged[valid], gndvi[valid] < threshold),
           "the class of some pixel does not correspond to GNDVI < threshold")
    verify(n_tot == int(np.count_nonzero(valid)), "total != valid pixels of the mask")
    verify(n_dam == int(np.count_nonzero(damaged)), "inconsistent count of damaged pixels")
    verify(sev == 100.0 * np.count_nonzero(damaged) / np.count_nonzero(valid),
           "global severity not reproducible")


def audit_bars(bars, rows):
    for bar, (_, f) in zip(bars, rows.iterrows()):
        from_px = round(100 * f["L1_Damaged_Pixels"] / f["L1_Total_Pixels"], 2)
        verify(bar.get_height() == f[COL_GLOBAL] == from_px,
               f"bar of {f['Capture']} = {bar.get_height()} is not the global severity")
        AUDIT["bars"] += 1
    verify(len(bars) == len(rows), "number of bars different from the number of captures")


# ==========================================================================
# FIGURES PER CAPTURE
# ==========================================================================
def overlay(rgb, valid, damaged, alpha=0.55):
    """Dimmed background; inside the valid mask, green = healthy and red = damaged."""
    out = rgb.astype(np.float32)
    out[~valid] *= 0.30
    healthy = valid & ~damaged
    for m, color in ((healthy, COLOR_HEALTHY), (damaged, COLOR_DAMAGED)):
        out[m] = (1 - alpha) * out[m] + alpha * np.array(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def calculation_lines(threshold, n_dam, n_tot, sev):
    return [f"GNDVI Baseline (M1 Median): {threshold:.4f}",
            f"Damaged Pixels (GNDVI < Base): {n_dam:,} | Total: {n_tot:,}",
            f"Severity: {sev:.2f}%"]


def info_box(ax, lines, fontsize):
    """
    Calculation data OUTSIDE the image, below the axis (presentation only).
    If the axis has a legend, the box is anchored below it so as not to
    cover it.
    """
    kw = dict(ha="left", va="top", fontsize=fontsize, color="white", family="DejaVu Sans Mono",
              linespacing=1.4, annotation_clip=False,
              bbox=dict(boxstyle="round,pad=0.45", facecolor="black", alpha=0.85, lw=0))
    leg = ax.get_legend()
    if leg is None:
        ax.annotate("\n".join(lines), xy=(0, -0.015), xycoords="axes fraction",
                    xytext=(4, -6), textcoords="offset points", **kw)
    else:
        ax.annotate("\n".join(lines), xy=(0, 0), xycoords=leg,
                    xytext=(4, -10), textcoords="offset points", **kw)


def legend(ax, n_healthy, n_dam, threshold):
    tot = max(n_healthy + n_dam, 1)
    ax.legend(handles=[
        Patch(facecolor=np.array(COLOR_HEALTHY) / 255,
              label=f"Healthy (GNDVI ≥ {threshold:.4f}): {100 * n_healthy / tot:.2f} %"),
        Patch(facecolor=np.array(COLOR_DAMAGED) / 255,
              label=f"Damaged (GNDVI < {threshold:.4f}): {100 * n_dam / tot:.2f} %")],
        # OUTSIDE the image, below the axis: it never covers the plant
        loc="upper left", bbox_to_anchor=(0, -0.015), borderaxespad=0, fontsize=8.5, framealpha=0.9)


def mask_figure(capture, mission, group, rgb_ms, valid, damaged, gndvi, threshold,
                n_dam, n_tot, sev, capture_median, n_full, path):
    ys, xs = np.nonzero(valid)
    y0, y1 = max(0, ys.min() - 60), min(valid.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(valid.shape[1], xs.max() + 61)
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.6))
    axs[0].imshow(rgb_ms[y0:y1, x0:x1])
    axs[0].set_title("Real color (registered RGB, visual background only)", fontsize=10, color=INK)

    g = np.where(valid, gndvi, np.nan)[y0:y1, x0:x1]
    im = axs[1].imshow(g, cmap="Greens", vmin=0.2, vmax=0.8, interpolation="nearest")
    axs[1].set_facecolor("#1a1a1a")
    axs[1].set_title(f"GNDVI inside the mask (median of this capture {capture_median:.4f})",
                     fontsize=10, color=INK)
    fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.01).set_label("GNDVI", fontsize=9)

    axs[2].imshow(overlay(rgb_ms, valid, damaged)[y0:y1, x0:x1], interpolation="nearest")
    axs[2].set_title("Healthy / damaged with respect to the M1 median of this mask\n"
                     f"{n_tot:,} px evaluated = uniform rarefaction of {n_full:,} "
                     f"({100 * n_tot / n_full:.1f} %)",
                     fontsize=10, color=INK)
    legend(axs[2], n_tot - n_dam, n_dam, threshold)
    info_box(axs[2], calculation_lines(threshold, n_dam, n_tot, sev)
             + [f"= {n_dam:,} / {n_tot:,} × 100"], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{capture} ({mission}, group {group})  |  "
                 + "  |  ".join(calculation_lines(threshold, n_dam, n_tot, sev)),
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_fig(fig, path, dpi=115, fit=True)


# ==========================================================================
# PROCESSING OF ONE CAPTURE
# ==========================================================================
def load_capture(npz, cube, layer):
    """(valid, gndvi, mask_pixels, pixels_without_gndvi): .npz mask on the cube."""
    print(f"    Loading strict mask layer: {layer}  ({npz.name}) on {cube.name}")
    layers = load_npz(npz)
    if layer not in layers:
        raise KeyError(f"layer '{layer}' is not in {npz.name} (there are: {sorted(layers)})")
    mask = layers[layer]
    gndvi = gndvi_from_cube(cube, mask.shape)
    valid = mask & np.isfinite(gndvi)
    if not valid.any():
        raise RuntimeError("mask without valid GNDVI pixels")
    return valid, gndvi, int(mask.sum()), int(mask.sum() - valid.sum())


# ==========================================================================
# QUARTERING: 4 quadrants around the centroid of the evaluated mask
# ==========================================================================
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")   # top left, top right, bottom left, bottom right
QUARTERING_CENTER_CRITERION = "centroid of the evaluated mask (rarefied)"


def quartering(evaluated, damaged):
    """
    Splits the EVALUATED mask (the rarefied one, the same as the global
    severity) into 4 quadrants with the cross passing through its centroid
    (cx, cy) = mean of X and of Y:
        Q1 = x < cx, y < cy (top left)        Q2 = x >= cx, y < cy (top right)
        Q3 = x < cx, y >= cy (bottom left)    Q4 = x >= cx, y >= cy (bottom right)
    The partition is exact: each pixel falls in ONE quadrant. Severity of Q
    = damaged of Q / total of Q x 100; if Q has no pixels it is NaN and
    does not enter the mean.
    The quartering mean is the ARITHMETIC mean of the valid severities: it
    weighs the 4 quadrants equally even if they have different numbers of
    pixels, so in general it does NOT match the global severity (which is
    the pixel-weighted mean).
    It only reads `evaluated` and `damaged`: it modifies nothing of Level 1.
    """
    ys, xs = np.nonzero(evaluated)
    verify(len(xs) > 0, "quartering on an empty mask")
    cx, cy = float(xs.mean()), float(ys.mean())
    dam = damaged[ys, xs]
    left, top = xs < cx, ys < cy
    selections = (top & left, top & ~left, ~top & left, ~top & ~left)
    quad = OrderedDict()
    for q, sel in zip(QUADRANTS, selections):
        n_t, n_d = int(sel.sum()), int((dam & sel).sum())
        quad[q] = (n_t, n_d, severity(n_d, n_t))
    # audit: exact partition and independent recount by cropping the image
    # (for whole columns/rows, x < cx  <=>  x < ceil(cx))
    verify(sum(t for t, _, _ in quad.values()) == len(xs),
           "the quadrants do not add up to the evaluated pixels")
    verify(sum(d for _, d, _ in quad.values()) == int(dam.sum()),
           "the quadrants do not add up to the damaged pixels")
    xc, yc = int(np.ceil(cx)), int(np.ceil(cy))
    m_dam = evaluated & damaged
    for q, (sy, sx) in zip(QUADRANTS, ((np.s_[:yc], np.s_[:xc]), (np.s_[:yc], np.s_[xc:]),
                                        (np.s_[yc:], np.s_[:xc]), (np.s_[yc:], np.s_[xc:]))):
        verify((int(evaluated[sy, sx].sum()), int(m_dam[sy, sx].sum())) == quad[q][:2],
               f"{q}: the independent crop does not reproduce the quadrant count")
    valid = [s for _, _, s in quad.values() if not np.isnan(s)]
    mean = float(np.mean(valid)) if valid else float("nan")
    if valid:
        verify(abs(mean - sum(valid) / len(valid)) < 1e-9,
               "mean of quadrants miscalculated")
    AUDIT["quarterings"] += 1
    return cx, cy, quad, mean


def quartering_columns(cx, cy, quad, mean):
    """New CSV columns (added at the end of the capture row)."""
    col = OrderedDict([("Quartering_Center_Criterion", QUARTERING_CENTER_CRITERION),
                       ("Quartering_Center_X_px", round(cx, 1)),
                       ("Quartering_Center_Y_px", round(cy, 1))])
    for q, (n_t, n_d, s) in quad.items():
        col[f"{q}_Total_Pixels"] = n_t
        col[f"{q}_Damaged_Pixels"] = n_d
        col[f"{q}_Severity_pct"] = round(s, 2) if not np.isnan(s) else np.nan
    col["Quartering_N_Valid_Quadrants"] = sum(not np.isnan(s) for _, _, s in quad.values())
    col["Mean_Quadrant_Severity_pct"] = round(mean, 2) if not np.isnan(mean) else np.nan
    return col


def quartering_text(quad, mean):
    return (" | ".join(f"{q} {d:,}/{t:,}=" + ("NaN" if np.isnan(s) else f"{s:.1f}%")
                       for q, (t, d, s) in quad.items())
            + f" | Mean Quadrant Severity: {mean:.2f}%")


def draw_quartering(ax, capture_quartering, x0, y0, color="white"):
    """Dotted cross through the centroid + label of each quadrant in its corner."""
    cx, cy, quad, _ = capture_quartering
    style = dict(color=color, alpha=0.7, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    ax.axvline(cx - x0, **style)
    ax.axhline(cy - y0, **style)
    corners = {"Q1": (0.01, 0.99, "left", "top"), "Q2": (0.99, 0.99, "right", "top"),
               "Q3": (0.01, 0.01, "left", "bottom"), "Q4": (0.99, 0.01, "right", "bottom")}
    for q, (_, _, s) in quad.items():
        xa, ya, ha, va = corners[q]
        ax.text(xa, ya, f"{q} " + ("NaN" if np.isnan(s) else f"{s:.1f} %"),
                transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color="white", zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.45, lw=0))


def quartering_figure(capture, mission, group, background, evaluated, capture_quartering,
                      sev_global, path):
    """
    PNG dedicated to the quartering: the whole evaluated mask (`background`
    = the same class map of the main map), the centroid (cx, cy) marked,
    the cross that splits the image into Q1-Q4 and the severity of each
    quadrant. It only draws: the numbers come from quartering(), nothing is
    recomputed.
    """
    cx, cy, quad, mean = capture_quartering
    ys, xs = np.nonzero(evaluated)
    y0, y1 = max(0, ys.min() - 60), min(evaluated.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(evaluated.shape[1], xs.max() + 61)
    fig, ax = plt.subplots(figsize=(8.4, 7.6))
    ax.imshow(background[y0:y1, x0:x1], interpolation="nearest")
    draw_quartering(ax, capture_quartering, x0, y0, color="#ffd400")
    ax.plot(cx - x0, cy - y0, marker="o", markersize=11, markerfacecolor="#ffd400",
            markeredgecolor="black", markeredgewidth=1.8, zorder=6)
    ax.annotate(f"center ({cx:.1f}, {cy:.1f})", (cx - x0, cy - y0), xytext=(9, 9),
                textcoords="offset points", fontsize=8.5, color="white", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6, lw=0))
    ax.set_title(f"{capture} ({mission}) -- group {group}\n"
                 "Quartering of the evaluated mask: cross through its centroid (mean of X and Y)",
                 fontsize=10.5, color=INK)
    lines = [f"Center (X, Y): ({cx:.1f}, {cy:.1f}) px"]
    for q, (n_t, n_d, s) in quad.items():
        lines.append(f"{q}: {n_d:,} / {n_t:,} = " + ("NaN (no pixels)" if np.isnan(s)
                                                     else f"{s:.2f} %"))
    lines += [f"Mean Quadrant Severity: {mean:.2f}%",
              f"(Global severity, pixel-weighted: {sev_global:.2f}%)"]
    info_box(ax, lines, fontsize=8.5)
    ax.axis("off")
    fig.tight_layout()
    save_fig(fig, path, dpi=120, fit=True)


def process_capture(mask_id_, visit, mission, jpg, band_g, prepared, threshold, layer,
                    n_target):
    capture = f"{mask_id_}_{visit}"
    group = group_of(mask_id_)
    # valid ALREADY rarefied; n_full / full_median: the whole valid mask
    valid, gndvi, n_mask, without_gndvi, n_full, full_median = prepared
    values = gndvi[valid]

    # ---- LEVEL 1 ---------------------------------------------------------------
    damaged = np.zeros_like(valid)
    damaged[valid] = values < threshold
    n_tot = int(valid.sum())
    verify(n_tot == n_target, f"{capture}: {n_tot} px evaluated, {n_target} were expected")
    n_dam = int(damaged.sum())
    sev = severity(n_dam, n_tot)
    audit_global(valid, damaged, gndvi, threshold, n_dam, n_tot, sev)
    signature_l1 = (n_dam, n_tot, sev)
    capture_median = float(np.median(values))
    print(f"    LEVEL 1: GNDVI median {capture_median:.4f} vs base {threshold:.4f} | "
          f"Damaged Pixels: {n_dam:,} | Total: {n_tot:,} | Severity: {sev:.2f}%"
          f" | rarefaction {n_tot:,}/{n_full:,} px"
          + (f" | {without_gndvi} mask px without GNDVI (saturated) excluded" if without_gndvi else ""))

    row = OrderedDict([
        ("Capture", capture), ("Mask", mask_id_), ("Group", group), ("Mission", mission),
        ("Visit", visit),
        ("Is_Baseline", mission == "M1"), ("Mask_Layer_npz", layer),
        ("GNDVI_Source", "co-registered cube (outputs/cubes)"),
        (COL_THRESHOLD, round(threshold, 6)),
        ("L1_GNDVI_Capture_Median", round(capture_median, 6)),
        ("L1_GNDVI_Capture_Mean", round(float(values.mean()), 6)),
        ("L1_GNDVI_Capture_p25", round(float(np.percentile(values, 25)), 6)),
        ("L1_GNDVI_Capture_p75", round(float(np.percentile(values, 75)), 6)),
        ("L1_GNDVI_Full_Mask_Median", round(full_median, 6)),
        ("L1_Mask_Pixels", n_mask), ("L1_Pixels_Without_GNDVI_Excluded", without_gndvi),
        ("L1_Full_Valid_Pixels", n_full),
        ("L1_Rarefaction_Fraction", round(n_tot / n_full, 6)),
        ("L1_Total_Pixels", n_tot), ("L1_Damaged_Pixels", n_dam),
        ("L1_Healthy_Pixels", n_tot - n_dam),
        (COL_GLOBAL, round(sev, 2)),
    ])

    rgb_ms, inliers = rgb_background(jpg, band_g, valid.shape)
    row["RGB_Registration_Inliers_Visual_Only"] = inliers

    # ---- QUARTERING: 4 quadrants around the centroid (it is ADDED; it does not touch L1) ---
    capture_quartering = quartering(valid, damaged)
    row.update(quartering_columns(*capture_quartering))
    print(f"    QUARTERING (center {capture_quartering[0]:.1f},{capture_quartering[1]:.1f}): "
          + quartering_text(*capture_quartering[2:]))
    verify((int(damaged.sum()), int(valid.sum()),
            severity(int(damaged.sum()), int(valid.sum()))) == signature_l1,
           "the quartering altered the global severity")
    AUDIT["captures"] += 1

    map_folder = MAPS_FOLDER / group / mask_id_
    map_folder.mkdir(parents=True, exist_ok=True)
    mask_figure(capture, mission, group, rgb_ms, valid, damaged, gndvi, threshold,
                n_dam, n_tot, sev, capture_median, n_full,
                map_folder / f"{capture}_gndvi_severity_map.png")
    (QUARTERING_FOLDER / group).mkdir(parents=True, exist_ok=True)
    quartering_figure(capture, mission, group, overlay(rgb_ms, valid, damaged), valid,
                      capture_quartering, sev, QUARTERING_FOLDER / group / f"{capture}_quartering.png")
    return row


# ==========================================================================
# COMPARISON FIGURES
# ==========================================================================
def axes_style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK_SECONDARY, length=0)


def general_plot(df, missions, group):
    """General plot EXCLUSIVE to one group (Nacional or CCN51)."""
    d = df[df.Group == group]
    masks = sorted(d["Mask"].unique(), key=taxonomic_key)
    verify(all(group_of(m) == group for m in masks), f"foreign mask in the {group} plot")
    n_px = int(d["L1_Total_Pixels"].iloc[0])
    width = 0.8 / len(missions)
    x = np.arange(len(masks))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.55 * len(masks) + 2.5), 5.2))
    for j, (mission, visit) in enumerate(missions.items()):
        rows = [d[(d.Mask == m) & (d.Mission == mission)] for m in masks]
        verify(all(len(f) <= 1 for f in rows), "duplicated capture in the table")
        if not any(len(f) for f in rows):
            continue
        sub = pd.concat([f for f in rows if len(f)])
        pos = [x[i] + (j - (len(missions) - 1) / 2) * width for i, f in enumerate(rows) if len(f)]
        bars = ax.bar(pos, sub[COL_GLOBAL].to_numpy(), width=width * 0.92, color=MISSION_TONES[j],
                      label=f"{mission} ({visit})" + (" -- baseline" if j == 0 else ""),
                      zorder=2)
        audit_bars(bars, sub)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=7, color=INK_SECONDARY)
    ax.axhline(50, color=INK_SECONDARY, linewidth=0.9, linestyle="--", zorder=3)
    # real physical value behind the 50 %: the GNDVI threshold (median of its M1) of each mask
    for i, m in enumerate(masks):
        thresholds_m = d.loc[d.Mask == m, COL_THRESHOLD].unique()
        verify(len(thresholds_m) == 1, f"{m}: threshold not unique in the general plot")
        ax.text(x[i], 52.0, f"Threshold: {thresholds_m[0]:.4f}", ha="center", va="bottom", fontsize=8,
                color=INK_SECONDARY, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none",
                          alpha=0.85))
    ax.set_xticks(x)
    ax.set_xticklabels(masks, fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("Global severity (%)  = pixels with GNDVI < M1 median", fontsize=9.5,
                  color=INK_SECONDARY)
    ax.set_title(f"Severity by GNDVI, group {group}\n"
                 f"threshold = median of Mission 1 of each "
                 f"mask -- {n_px:,} px per mask", fontsize=11, color=INK, loc="left")
    axes_style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=len(missions), loc="upper left")
    ax.set_ylim(0, max(d[COL_GLOBAL].max() * 1.25, 62))
    fig.text(0.01, 0.01, f".npz mask: {d['Mask_Layer_npz'].iloc[0]}, rarefied to {n_px:,} px  |  "
             "dashed line: 50 % = M1 by definition\n"
             "GNDVI of the co-registered cube  |  read the change with respect to M1  |  exploratory",
             fontsize=7.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_fig(fig, FIGURES_FOLDER / group / f"gndvi_baseline_general_severity_{group}.png",
             dpi=140)


def evolution_plot(d, mask_id_):
    group = group_of(mask_id_)
    d = d.sort_values("Visit")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    x = np.arange(len(d))
    vals = d[COL_GLOBAL].to_numpy()
    bars = ax.bar(x, vals, width=0.55, color=MISSION_TONES[:len(d)], zorder=2)
    audit_bars(bars, d)
    if d["Is_Baseline"].iloc[0]:
        ax.axhline(vals[0], color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=3)
    for xi, v, change, med in zip(x, vals, d["L1_Change_vs_M1_pts"], d["L1_GNDVI_Capture_Median"]):
        extra = "" if xi == 0 or pd.isna(change) else f" ({change:+.2f} pts)"
        ax.text(xi, v, f"{v:.2f} %{extra}\nGNDVI med. {med:.4f}", ha="center", va="bottom",
                fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}\n{v}"
                        for m, v in zip(d["Mission"], d["Visit"])],
                       fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("Global severity (%)", fontsize=10, color=INK_SECONDARY)
    ax.set_ylim(0, max(vals.max() * 1.3, 1))
    # threshold of ITS M1, read from the baseline row; all rows must carry the same one
    base = d[d["Is_Baseline"]]
    verify(len(base) == 1, f"{mask_id_}: exactly one M1 baseline row was expected")
    threshold = float(base[COL_THRESHOLD].iloc[0])
    verify(bool((d[COL_THRESHOLD] == threshold).all()),
           f"{mask_id_}: rows with a threshold different from that of its M1")
    ax.set_title(f"GNDVI severity evolution -- {mask_id_} ({group})",
                 fontsize=10, color=INK, loc="left", pad=24)
    ax.text(0, 1.015, f"GNDVI Threshold (Own M1 Median): {threshold:.4f}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9, color=INK, fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.3", facecolor="#f4f3ef",
                      edgecolor=INK_SECONDARY, linewidth=0.6))
    axes_style(ax)
    fig.text(0.01, 0.01, "dashed line = severity of its M1 (~50 % by definition)  |  "
             f"{int(d['L1_Total_Pixels'].iloc[0]):,} px per capture (rarefaction)",
             fontsize=7.5, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save_fig(fig, FIGURES_FOLDER / group / f"GNDVI_M1_Baseline_Evolution_{mask_id_}.png", dpi=140)


QUARTERING_META_COLUMNS = ["Capture", "Mask", "Group", "Mission", "Visit"]
# validated categorical palette (validate_palette.js, light mode: worst CVD
# pair 9.1, normal vision 22.9). Aqua and yellow fall below 3:1 against the
# background: that is why each Q also carries a different marker and the
# table quartering_evolution_<group>.csv gives the values.
QUADRANT_STYLE = {"Q1": ("#2a78d6", "o"), "Q2": ("#eb6834", "s"),
                  "Q3": ("#1baf7a", "^"), "Q4": ("#eda100", "D")}
QUADRANT_NAME = {"Q1": "Q1 top left", "Q2": "Q2 top right",
                 "Q3": "Q3 bottom left", "Q4": "Q4 bottom right"}


def quartering_table(d):
    """Sub-table of quartering ONLY: basic metadata + all the columns of quartering_columns()."""
    cols = [c for c in d.columns
            if c.startswith("Quartering_") or c[:3] in {f"{q}_" for q in QUADRANTS}
            or c == "Mean_Quadrant_Severity_pct"]
    verify(all(f"{q}_Severity_pct" in cols for q in QUADRANTS)
           and "Mean_Quadrant_Severity_pct" in cols,
           "quartering columns are missing in the general table")
    return d[QUARTERING_META_COLUMNS + cols].reset_index(drop=True)


def quartering_evolution_plot(df_mask, mask_id_):
    """
    Evolution per mission of the GNDVI severity of each quadrant (Q1-Q4) of
    ONE mask, with the mean of quadrants dotted. Lines and not grouped bars:
    4 series x 3 missions read better as trajectories. It only reads the
    DataFrame.
    """
    group = group_of(mask_id_)
    d = df_mask.sort_values("Visit")
    verify(bool((d["Mask"] == mask_id_).all()), f"{mask_id_}: foreign rows in the quartering")
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for q in QUADRANTS:
        color, marker = QUADRANT_STYLE[q]
        ax.plot(x, d[f"{q}_Severity_pct"].to_numpy(), color=color, marker=marker,
                markersize=7, linewidth=2, label=QUADRANT_NAME[q], zorder=3)
    mean = d["Mean_Quadrant_Severity_pct"].to_numpy()
    ax.plot(x, mean, color=INK, linewidth=2, linestyle=":", marker="o", markersize=4,
            label="Mean of quadrants", zorder=4)
    ax.set_xticks(x)
    # the value of the mean goes under each mission, not over the point: that way it does not cover markers
    ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}\n{v}\nmean "
                        + ("NaN" if np.isnan(p) else f"{p:.1f} %")
                        for m, v, p in zip(d["Mission"], d["Visit"], mean)],
                       fontsize=9, color=INK_SECONDARY)
    vals = d[[f"{q}_Severity_pct" for q in QUADRANTS]].to_numpy(dtype=float)
    ax.set_ylim(0, max(np.nanmax(vals) * 1.15, 1))
    ax.set_xlim(-0.3, len(d) - 0.7)
    ax.set_ylabel("GNDVI severity (%)", fontsize=10, color=INK_SECONDARY)
    ax.set_title(f"Quartering evolution (GNDVI) -- {mask_id_} ({group})",
                 fontsize=10, color=INK, loc="left")
    axes_style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.text(0.01, 0.01, "cross through the centroid of the evaluated mask  |  "
             f"{int(d['L1_Total_Pixels'].iloc[0]):,} px per capture (rarefaction per group)\n"
             "mean = arithmetic mean of the valid Qs (it is not the global severity)",
             fontsize=7, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_fig(fig, FIGURES_FOLDER / group / "quartering" / f"Quartering_Evolution_{mask_id_}.png",
             dpi=140)


def plot_quartering_bars_per_plant(df_group):
    """
    Grouped bars, one figure per mask of the group: in each mission, Q1-Q4
    side by side and a dashed segment with the GLOBAL GNDVI severity of the
    whole leaf (L1, pixel-weighted) of that date. Complements
    quartering_evolution_plot() (lines): here the magnitude of the
    quadrants within ONE date is compared better. It only reads the
    DataFrame.
    """
    for mask_id_, dm in df_group.groupby("Mask", sort=False):
        group = group_of(mask_id_)
        verify(bool((dm["Group"] == group).all()), f"{mask_id_}: rows of another group in the bars")
        d = dm.sort_values("Visit")
        x = np.arange(len(d))
        width = 0.8 / len(QUADRANTS)
        fig, ax = plt.subplots(figsize=(max(7.6, 1.9 * len(d) + 3.2), 4.8))
        for j, q in enumerate(QUADRANTS):
            vals = d[f"{q}_Severity_pct"].to_numpy(dtype=float)
            bars = ax.bar(x + (j - (len(QUADRANTS) - 1) / 2) * width, np.nan_to_num(vals),
                          width=width, color=QUADRANT_STYLE[q][0], edgecolor="white",
                          linewidth=1.5, label=QUADRANT_NAME[q], zorder=2)
            for b, v in zip(bars, vals):   # the bar draws exactly the value of the CSV
                verify(np.isnan(v) or abs(b.get_height() - v) < 1e-9,
                       f"{mask_id_} {q}: bar height different from the CSV")
        glob_sev = d[COL_GLOBAL].to_numpy(dtype=float)
        ax.hlines(glob_sev, x - 0.44, x + 0.44, colors=INK, linewidth=2, linestyles="--", zorder=3,
                  label="Global severity (whole leaf)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}{' (base)' if m == 'M1' else ''}\n{v}\nglobal {g:.1f} %"
                            for m, v, g in zip(d["Mission"], d["Visit"], glob_sev)],
                           fontsize=9, color=INK_SECONDARY)
        top = np.nanmax(np.r_[d[[f"{q}_Severity_pct" for q in QUADRANTS]].to_numpy(dtype=float).ravel(),
                              glob_sev])
        ax.set_ylim(0, max(top * 1.15, 1))
        ax.set_ylabel("GNDVI severity (%)", fontsize=10, color=INK_SECONDARY)
        ax.set_title(f"GNDVI severity per quadrant -- {mask_id_} ({group})",
                     fontsize=10, color=INK, loc="left")
        axes_style(ax)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
        fig.text(0.01, 0.01, "cross through the centroid of the evaluated mask  |  "
                 f"{int(d['L1_Total_Pixels'].iloc[0]):,} px per capture (rarefaction per group)\n"
                 "dashed = pixel-weighted global severity (it is not the mean of quadrants)",
                 fontsize=7, color=INK_SECONDARY)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        folder = FIGURES_FOLDER / group / "quartering"
        folder.mkdir(parents=True, exist_ok=True)
        save_fig(fig, folder / f"bars_{mask_id_}.png", dpi=140)


def summary_by_group(df):
    """Statistics of the global severity and of the GNDVI per group and mission (unit = mask)."""
    r = (df.groupby(["Group", "Mission"])
         .agg(N_Masks=("Mask", "nunique"),
              Pixels_per_Mask=("L1_Total_Pixels", "first"),
              Mean_Severity_pct=(COL_GLOBAL, "mean"),
              Median_Severity_pct=(COL_GLOBAL, "median"),
              SD_Severity_pct=(COL_GLOBAL, "std"),
              Min_Severity_pct=(COL_GLOBAL, "min"),
              Max_Severity_pct=(COL_GLOBAL, "max"),
              Mean_Change_vs_M1_pts=("L1_Change_vs_M1_pts", "mean"),
              SD_Change_vs_M1_pts=("L1_Change_vs_M1_pts", "std"),
              Mean_GNDVI_Median=("L1_GNDVI_Capture_Median", "mean"),
              SD_GNDVI_Median=("L1_GNDVI_Capture_Median", "std"))
         .reset_index())
    r["Group"] = pd.Categorical(r["Group"], categories=list(GROUPS), ordered=True)
    r = r.sort_values(["Group", "Mission"]).reset_index(drop=True)
    r["Group"] = r["Group"].astype(str)
    order = [list(GROUPS).index(g) for g in r["Group"]]
    verify(order == sorted(order), "summary by group outside the order Nacional -> CCN51")
    return r.round(4)


def contrast_with_master_indices(df, layer):
    """
    The GNDVI median per capture must reproduce the production table of
    the same method. It is not bit-identical: the pipeline uses
    (NIR - G) / (NIR + G + 1e-6) (`02_mask_and_indices.compute_indices`)
    and here the exact formula without eps is used; with reflectances of
    the order of 0.01 that moves the median ~5e-5. Tolerance 1e-3, one order
    below any interpretable difference.
    """
    method = METHOD_OF_LAYER.get(layer)
    path = paths.OUTPUTS / method / "tables" / "master_indices.csv" if method else None
    if path is None or not path.exists():
        print(f"  [warning] no master_indices for the layer '{layer}'; not contrasted")
        return
    im = pd.read_csv(path)
    im["Capture"] = im["plant"] + "_" + im["visit"].astype(str)
    m = df.merge(im[["Capture", "GNDVI_median", "n_valid_pixels"]], on="Capture", how="left")
    diff = (m["L1_GNDVI_Capture_Median"] - m["GNDVI_median"]).abs()
    ok = int((diff < 1e-3).sum())
    print(f"  [OK] GNDVI median per capture vs {path.relative_to(paths.OUTPUTS)}: {ok}/{len(m)} "
          f"captures match (max diff {diff.max():.2e}; expected because of the pipeline eps=1e-6)"
          if ok == len(m) else
          f"  [warning] GNDVI median vs {path.relative_to(paths.OUTPUTS)}: only {ok}/{len(m)} "
          f"match (max diff {diff.max():.4f}); check layer/mask")


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows console (cp1252) and accents
    ap = argparse.ArgumentParser(
        description="Severity by GNDVI with threshold = median of Mission 1 of each mask, "
                    "constant N pixels and outputs per group Nacional / CCN51.")
    ap.add_argument("--layer", default=DEFAULT_LAYER,
                    help=f".npz layer that defines the mask (default {DEFAULT_LAYER})")
    ap.add_argument("--n-pixels", type=int, default=None,
                    help="pixels per mask after rarefaction, common to both groups "
                         "(default: the smallest valid mask OF EACH group; it cannot exceed it)")
    args = ap.parse_args()

    clean_previous_outputs()
    captures = list_captures()          # reads from the plant_XX folders
    if not captures:
        sys.exit("No captures with RGB photo + G band + .npz + cube")
    visits = sorted({t[1] for t in captures})
    missions = OrderedDict((f"M{i}", v) for i, v in enumerate(visits, 1))
    mission_of = {v: m for m, v in missions.items()}
    print(f"  {len(captures)} captures | missions: " + ", ".join(f"{m}={v}" for m, v in missions.items()))
    print("  [OK] GNDVI = (NIR - G) / (NIR + G) on the co-registered CUBE, in the same frame "
          "as the .npz mask (no homography in the calculation)")

    # ---- PREPARATION: all captures, then N per group and rarefaction ------------
    print("\n=== PREPARATION of the masks (.npz mask on the cube) ===")
    prepared, by_mask, capture_group = OrderedDict(), OrderedDict(), {}
    # STRICT processing order (Nacional 01-05 -> CCN51 06-08, then visit),
    # without depending on the alphabetical order of the glob. The
    # rarefaction does not depend on the order: its seed is fixed + crc32 of
    # the capture.
    captures = sorted(captures, key=lambda t: (taxonomic_key(mask_id(t[0])), t[1]))
    for plant, visit, jpg, g, npz, cube in captures:
        mid = mask_id(plant)
        capture = f"{mid}_{visit}"
        print(f"  -- {capture} ({mission_of[visit]}, group {group_of(mid)})")
        try:
            prepared[capture] = load_capture(npz, cube, args.layer)
        except (RuntimeError, KeyError, ValueError) as e:
            print(f"    [ERROR] {e}; capture skipped")
            continue
        capture_group[capture] = group_of(mid)
        by_mask.setdefault(mid, []).append((visit, jpg, g))
    if not prepared:
        sys.exit("No capture could be prepared")
    full = {t: int(p[0].sum()) for t, p in prepared.items()}
    print("\n=== SCALING: uniform rarefaction, INDEPENDENT N per biological group ===")
    n_group = target_n_per_group(full, capture_group, args.n_pixels)
    for capture, (valid, gndvi, n_mask, without_gndvi) in prepared.items():
        full_median = float(np.median(gndvi[valid]))
        prepared[capture] = (rarefy(valid, n_group[capture_group[capture]], capture), gndvi,
                             n_mask, without_gndvi, full[capture], full_median)

    thresholds, rows = OrderedDict(), []
    for mid in sorted(by_mask, key=taxonomic_key):
        entries = sorted(by_mask[mid])            # by visit
        group = group_of(mid)
        print(f"\n=== {mid} ({group}) ===")
        capture_m1 = f"{mid}_{missions['M1']}"
        if capture_m1 not in prepared:
            print(f"  [WARNING] {mid} without a valid Mission 1 capture: no base threshold, "
                  "skipped")
            continue
        valid_m1, gndvi_m1 = prepared[capture_m1][:2]
        threshold = float(np.median(gndvi_m1[valid_m1]))
        thresholds[mid] = threshold
        print(f"  GNDVI_Baseline_Threshold ({mid}, median of its M1 {missions['M1']}): {threshold:.4f}  "
              f"over {int(valid_m1.sum()):,} px (rarefied)")
        for visit, jpg, g in entries:
            capture = f"{mid}_{visit}"
            print(f"  -- {capture} ({mission_of[visit]})")
            try:
                rows.append(process_capture(mid, visit, mission_of[visit], jpg, g,
                                            prepared[capture], threshold, args.layer,
                                            n_group[group]))
            except AuditError:
                raise
            except (RuntimeError, KeyError, ValueError) as e:
                print(f"    [ERROR] {e}; capture skipped")

    if not rows:
        sys.exit("No capture was processed")
    df = sort_taxonomic(pd.DataFrame(rows), extra=("Visit",))
    ref = df[df.Is_Baseline].set_index("Mask")[COL_GLOBAL]
    df.insert(df.columns.get_loc(COL_GLOBAL) + 1, "L1_Change_vs_M1_pts",
              (df[COL_GLOBAL] - df["Mask"].map(ref)).round(2))
    csv_path = TABLES_FOLDER / "gndvi_baseline_severity_comparison_masks.csv"
    save_csv(df, csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig")   # what is delivered is what is plotted
    summary = summary_by_group(df)
    save_csv(summary, TABLES_FOLDER / "gndvi_severity_summary_by_group.csv")

    print("\n=== CHECKS ===")
    verify(bool((df["L1_Total_Pixels"] == df["Group"].map(n_group)).all()),
           "some capture was not evaluated with the N of its group")
    print(f"  [OK] The {len(df)} captures were evaluated with exactly the N of their group: "
          + ", ".join(f"{g} {n:,} px" for g, n in n_group.items()))
    for _, f in df[df.Is_Baseline].iterrows():
        verify(f[COL_GLOBAL] <= 50.0, f"{f['Capture']}: M1 with more than 50 % below its own median")
    print("  [OK] In M1 each mask stays <= 50 % below its median (expected by definition)")
    # the contrast with the production table uses the median of the FULL mask
    # and the capture name of the inputs (plant_XX), which is how it is indexed
    contrast_with_master_indices(
        df.assign(Capture=df["Capture"].map(data_capture),
                  L1_GNDVI_Capture_Median=df["L1_GNDVI_Full_Mask_Median"]), args.layer)
    diff_rar = (df["L1_GNDVI_Capture_Median"] - df["L1_GNDVI_Full_Mask_Median"]).abs()
    print(f"  [OK] Rarefied GNDVI median vs full mask: max diff {diff_rar.max():.2e} "
          f"(mean {diff_rar.mean():.2e})")
    for group in GROUPS:
        d = df[df.Group == group]
        if d.empty:
            print(f"  [warning] group {group} without processed captures")
            continue
        (TABLES_FOLDER / group).mkdir(parents=True, exist_ok=True)
        (FIGURES_FOLDER / group).mkdir(parents=True, exist_ok=True)
        save_csv(d, TABLES_FOLDER / group / f"gndvi_baseline_severity_comparison_{group}.csv")
        save_csv(quartering_table(d), TABLES_FOLDER / group / f"quartering_evolution_{group}.csv")
        general_plot(df, missions, group)
        (FIGURES_FOLDER / group / "quartering").mkdir(parents=True, exist_ok=True)
        for mid, dm in d.groupby("Mask", sort=False):   # d already comes sorted
            evolution_plot(dm, mid)
            quartering_evolution_plot(dm, mid)
        plot_quartering_bars_per_plant(d)

    # ---- FINAL REPORT ----------------------------------------------------------
    print("\n" + "=" * 78 + "\nFINAL REPORT\n" + "=" * 78)
    print("\nConstant N per mask WITHIN each group (uniform rarefaction, seed "
          f"{RAREFACTION_SEED} + crc32 of the capture):")
    for group, n in n_group.items():
        print(f"  n_target_{group}: {n:,} px")
    print("\nGNDVI threshold (median of Mission 1) of each mask:")
    for mid in sorted(thresholds, key=taxonomic_key):
        u = thresholds[mid]
        print(f"  {mid} ({group_of(mid)}): {u:.4f}")
    for group in GROUPS:
        piv = df[df.Group == group].pivot(index="Mask", columns="Mission", values=COL_GLOBAL)
        if piv.empty:
            continue
        piv = piv.loc[sorted(piv.index, key=taxonomic_key), sorted(piv.columns)]
        print(f"\nGlobal severity -- group {group} ({' / '.join(piv.columns)}):")
        for mid, r in piv.iterrows():
            print(f"  {mid}: " + " / ".join(f"{r[m]:6.2f} %" for m in piv.columns))
    print("\nSummary by group (unit = mask):")
    print(summary[["Group", "Mission", "N_Masks", "Mean_Severity_pct", "SD_Severity_pct",
                   "Mean_Change_vs_M1_pts", "Mean_GNDVI_Median"]].to_string(index=False))
    print(f"\n[OK] MATHEMATICAL AUDIT PASSED: {AUDIT['checks']:,} checks, 0 failures")
    print(f"  - Rarefaction: {AUDIT['rarefactions']} masks with EXACTLY the N of their "
          "group (" + ", ".join(f"{g} {n:,} px" for g, n in n_group.items())
          + "), all inside their original valid mask")
    print(f"  - Level 1: {AUDIT['captures']} captures; damaged == GNDVI < threshold of ITS mask, "
          "only evaluated pixels")
    print(f"  - Quartering: {AUDIT['quarterings']} captures in 4 quadrants by the centroid; "
          "exact partition and independent recount by cropping")
    print(f"  - Plots: {AUDIT['bars']} bars == {COL_GLOBAL} recomputed from pixels")
    print(f"\nPrior cleanup: {sum(CLEANED.values())} old files deleted")
    print(f"\nFiles generated: {len(WRITTEN)}  -- root: {OUTPUT_FOLDER}")
    groups = OrderedDict()
    for r in WRITTEN:
        groups.setdefault(r.parent, []).append(r.name)
    for folder, names in groups.items():
        rel = folder.relative_to(OUTPUT_FOLDER)
        if len(names) <= 10:
            print(f"  * {rel}/")
            for n in names:
                print(f"      - {n}")
        else:
            print(f"  * {rel}/  ({len(names)}: {names[0]} ... {names[-1]})")


if __name__ == "__main__":
    main()
