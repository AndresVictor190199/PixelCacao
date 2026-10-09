"""
05_batch_indices.py
===================
Processes ALL the captures of a campaign (8 plants x 3 visits = 24 --
Mission 4 is not processed, see CLAUDE.md) and produces:
    - one map per capture of CI_RE, GNDVI and NDVI (for visual inspection / QA)
    - one summary row per capture in a master CSV

FOLDER STRUCTURE THIS SCRIPT ASSUMES
------------------------------------
    data/
      plant_01/
        visit_2026-07-06/
            DJI_..._MS_G.TIF
            DJI_..._MS_R.TIF
            DJI_..._MS_RE.TIF
            DJI_..._MS_NIR.TIF
            DJI_..._D.JPG          (RGB, optional, only for checking)
        visit_2026-07-14/
        visit_2026-07-20/
      plant_02/
        ...
      ...
      plant_08/

Why organize it this way and not let the script guess which photo is which
plant: the M3M file name (DJI sequence number) says nothing about which
plant you photographed. With only 24 captures, sorting them by hand into
folders (looking at the _D JPG of each one) is faster and much more
reliable than programming a heuristic. Do it once when downloading the
data from the SD card.

Requirements: the same as scripts 01 and 02.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# LOADING SCRIPTS 01 AND 02 WITHOUT RENAMING THEM
# --------------------------------------------------------------------------
# Python cannot "import 01_preprocessing" because a module name cannot
# start with a digit. They are loaded by file path instead.

def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

BASE = Path(__file__).parent
prep = _import(BASE / "01_preprocessing.py", "prep")
seg  = _import(BASE / "02_mask_and_indices.py", "seg")
mr   = _import(BASE / "11_rgb_mask.py", "mr")
paths = _import(BASE / "paths.py", "paths")


# --------------------------------------------------------------------------
# STEP 5.1 - DISCOVER CAPTURES INSIDE A FOLDER
# --------------------------------------------------------------------------

def find_prefix(folder):
    """
    Looks in 'folder' for the 4 _G/_R/_RE/_NIR.TIF files that share a
    prefix and returns that prefix. Fails loudly if a band is missing or
    if there is more than one capture in the same folder (there should not
    be, with the structure of 1 capture per visit folder).
    """
    folder = Path(folder)
    candidates = sorted(folder.glob("*_MS_NIR.TIF"))
    if len(candidates) == 0:
        raise FileNotFoundError(f"No *_MS_NIR.TIF found in {folder}")
    if len(candidates) > 1:
        raise ValueError(
            f"There are {len(candidates)} captures in {folder}, 1 was expected. "
            "Check that each visit folder has a single capture."
        )
    prefix = candidates[0].name.replace("_MS_NIR.TIF", "_MS")
    for band in prep.BANDS:
        if not (folder / f"{prefix}_{band}.TIF").exists():
            raise FileNotFoundError(f"Band {band} is missing in {folder}")
    return prefix


def list_captures(data_folder):
    """
    Walks data/plant_XX/visit_YYYY-MM-DD/ and returns a list of dicts
    {plant, visit, folder, prefix}, one per capture found.
    """
    data_folder = Path(data_folder)
    captures = []
    for plant_folder in sorted(data_folder.glob("plant_*")):
        plant = plant_folder.name
        for visit_folder in sorted(plant_folder.glob("visit_*")):
            visit = visit_folder.name.replace("visit_", "")
            try:
                prefix = find_prefix(visit_folder)
            except (FileNotFoundError, ValueError) as e:
                print(f"  SKIPPED {visit_folder}: {e}")
                continue
            captures.append({
                "plant": plant, "visit": visit,
                "folder": visit_folder, "prefix": prefix,
            })
    print(f"Captures found: {len(captures)}")
    return captures


# --------------------------------------------------------------------------
# STEP 5.2 - PROCESS ONE CAPTURE (preprocessing + indices + mask)
# --------------------------------------------------------------------------

def process_one_capture(capture, flat_fields, mask_method=None, reuse_cube=True):
    """
    Runs the full pipeline on one capture, in no_panel mode (relative
    reflectance corrected by gain + irradiance, without conversion to
    absolute physical units -- see the methodological decision to report
    CI_RE as a relative index):
        01_preprocessing     -> co-registered pseudo-reflectance cube
        02_indices           -> index maps
        mask                 -> valid leaf pixels (see mask_method)

    mask_method : "spectral" (default), "exg" or "sam2"
        How the valid-leaf mask is built. The three ways were compared in
        script 12 against an independent color reference
        (`outputs/mask_evaluation.csv`, see CLAUDE.md "Fifth round")
        BEFORE touching this function:
          - "spectral": seg.leaf_mask() on the MS cube -- the original
            method. Includes on average 11.2% tarp in the mask (up to
            27.8% in the worst case).
          - "exg": mr.mask_from_rgb() with excess green on the RGB photo,
            transferred to the MS cube by homography. RECOMMENDED by the
            comparison: ~0% tarp included.
          - "sam2": the same but segmenting with SAM2 instead of ExG. It
            fills the gaps between leaves with pot/soil/shadow (3.8%
            contamination measured) -- available in the framework but NOT
            recommended for computing leaf indices (see the docstring of
            mr.segment_rgb_sam2).
        The default comes from `paths.DEFAULT_METHOD` (today "exg", the
        method chosen for this experiment). The historical results with
        the spectral mask remain intact in `outputs/spectral/`.

    reuse_cube : bool
        If the cube of that capture already exists in outputs/cubes/, it is
        loaded instead of repeating preprocessing + co-registration (the
        slowest part of the pipeline). The reflectance cube does NOT depend
        on the mask method, so trying "exg"/"sam2" on already processed
        captures does not require touching the raw TIFFs again.

    Saves (paths resolved by paths.py -- the method is a FOLDER, not a
    suffix, so one method never overwrites the results of another):
        outputs/cubes/<plant>_<visit>_cube.npy          the reflectance cube,
                                                        SHARED between methods
        outputs/<method>/maps/..._<IND>.png             false-color QA map
        outputs/<method>/pixels/..._<IND>_px.npy        valid pixels of IND
                                                        inside the mask,
                                                        for CI_RE, GNDVI, NDVI

    Returns a dict with the summary (median, spread, n_pixels) of EACH
    index, plus `pct_RE_saturated_in_mask` and `CI_RE_reliable` (see
    below), ready for one row of the master CSV.
    """
    mask_method = mask_method or paths.DEFAULT_METHOD
    plant, visit = capture["plant"], capture["visit"]
    base_name = f"{plant}_{visit}"
    print(f"\n=== {base_name}  (mask: {mask_method}) ===")

    cube_path = paths.cube(plant, visit)
    if reuse_cube and cube_path.exists():
        cube = np.load(cube_path)
    else:
        cube = prep.process_capture(
            capture["folder"], capture["prefix"],
            flat_fields=flat_fields, mode="no_panel",
        )
        np.save(cube_path, cube)

    indices = seg.compute_indices(cube)

    mask_info = {}
    if mask_method == "spectral":
        mask = seg.leaf_mask(cube)
    else:
        mask, mask_info = mr.mask_from_rgb(
            capture["folder"], capture["prefix"], cube, method=mask_method)

    for index_name in ["CI_RE", "GNDVI", "NDVI"]:
        valid_px = indices[index_name][mask]
        valid_px = valid_px[np.isfinite(valid_px)]
        np.save(paths.px(plant, visit, index_name, mask_method), valid_px)

    # false-color QA maps: green = high, red = low, gray = outside the
    # mask. One per main index, so you can cross-check visually which leaf
    # was left outside the mask (white) against which leaf was left
    # uncolored INSIDE the mask because of saturated RE (white too, but
    # only in the CI_RE map -- NDVI and GNDVI do not depend on RE, so there
    # white means "outside the mask" without ambiguity).
    for index_name in ["CI_RE", "GNDVI", "NDVI"]:
        title = (base_name if mask_method == "spectral"
                 else f"{base_name} ({mask_method})")
        _save_qa_map(indices[index_name], mask,
                     paths.map_file(plant, visit, index_name, mask_method),
                     title=title, index_name=index_name)

    # % of the final mask where RE is saturated (NaN) -- see Problem B in
    # CLAUDE.md. CI_RE = NIR/RE - 1 depends entirely on RE, so when a large
    # part of the mask saturates in RE, the CI_RE median is computed on a
    # small, biased sample of the few pixels that survived unsaturated
    # (confirmed with plant_06/plant_08, Mission 3: they stayed high in
    # CI_RE with the mask already clean of background, but GNDVI -- which
    # does not use RE -- showed nothing odd). The capture is not discarded
    # automatically; it is flagged so you can decide case by case whether
    # CI_RE is reliable there, without having to check it by hand every
    # time.
    re_band = cube[..., seg.IDX["RE"]]
    n_mask = int(mask.sum())
    pct_re_saturated = (
        100 * np.isnan(re_band)[mask].sum() / n_mask if n_mask else np.nan
    )

    row = {"plant": capture["plant"], "visit": capture["visit"],
           "mask_method": mask_method,
           "n_valid_pixels": n_mask,
           "pct_RE_saturated_in_mask": float(pct_re_saturated),
           "CI_RE_reliable": bool(pct_re_saturated <= 20)}
    if mask_info:
        row["mask_registration_inliers"] = mask_info.get("inliers")
        row["mask_sam2_score"] = mask_info.get("score_sam")
    for index_name, index_map in indices.items():
        v = index_map[mask]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            row[f"{index_name}_median"] = np.nan
            row[f"{index_name}_iqr"] = np.nan
            continue
        row[f"{index_name}_median"] = float(np.median(v))
        row[f"{index_name}_iqr"] = float(
            np.percentile(v, 75) - np.percentile(v, 25)
        )
    return row


def _save_qa_map(index_map, mask, output_path, title, index_name="CI_RE"):
    """Saves a PNG image of the index, only inside the mask."""
    vis = np.where(mask, index_map, np.nan)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(vis, cmap="RdYlGn")
    ax.set_title(f"{index_name} - {title}")
    ax.axis("off")
    fig.colorbar(im, ax=ax, label=index_name, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# STEP 5.3 - ORCHESTRATOR OF THE FULL BATCH
# --------------------------------------------------------------------------

def process_batch(data_folder=None, flat_fields_folder=None,
                  mask_method=None):
    """
    Processes the 24 (or however many there are) captures and writes the
    master CSV. no_panel mode: relative index, not absolute reflectance --
    consistent with the decision to report CI_RE without converting to
    calibrated chlorophyll.

    Parameters
    ----------
    data_folder : Path to data/ (see the structure at the top of the file)
    flat_fields_folder : Path to the .npz generated with build_flat_field()
                         for each band, or None to skip the vignetting
                         correction. If you did not capture reference
                         photos (uniform surface) for this, use None -- the
                         result is still valid for a preliminary
                         comparison, only with a bit more noise towards the
                         edges of the image.
    mask_method : "exg" (default, see paths.DEFAULT_METHOD), "spectral" or
                  "sam2". See the docstring of process_one_capture() for
                  the detail of each one and the numbers of the comparison
                  (script 12). Each method writes to its own folder
                  `outputs/<method>/`, so running one never overwrites the
                  results of another.
    """
    mask_method = mask_method or paths.DEFAULT_METHOD
    data_folder = Path(data_folder or paths.DATA)

    if flat_fields_folder is not None:
        flat_fields = dict(np.load(str(flat_fields_folder)))
    else:
        flat_fields = None
        print("WARNING: processing without vignetting correction (flat field=None).")

    if mask_method == "sam2":
        print("WARNING: SAM2 segments the plant OBJECT and fills the gaps between "
              "leaves with pot, soil and shadow (3.8 % background included, "
              "script 12). It is useful for canopy area or growth, NOT for "
              "averaging leaf indices -- use 'exg' for that.")

    captures = list_captures(data_folder)
    rows = []
    for capture in captures:
        try:
            row = process_one_capture(capture, flat_fields,
                                      mask_method=mask_method)
            rows.append(row)
        except Exception as e:
            print(f"  ERROR processing {capture['plant']} {capture['visit']}: {e}")

    df = pd.DataFrame(rows).sort_values(["plant", "visit"])
    csv_path = paths.table("master_indices", mask_method)
    df.to_csv(csv_path, index=False)
    print(f"\nMaster CSV: {csv_path}  ({len(df)} rows)")
    return df


# --------------------------------------------------------------------------
# STEP 5.4 - QUICK INSPECTION: TEMPORAL EVOLUTION PER PLANT
# --------------------------------------------------------------------------

def plot_time_series(df, index="GNDVI_median", output=None):
    """
    One line per plant across the 4 visits. It serves as a first look at
    data quality before thinking about chlorophyll or cadmium: if one
    plant deviates sharply from the others in a single visit, suspect the
    capture first (cloudiness, badly framed panel, blur) before a real
    physiological change.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for plant, group in df.groupby("plant"):
        group = group.sort_values("visit")
        ax.plot(group["visit"], group[index], marker="o", label=plant)
    ax.set_xlabel("Visit")
    ax.set_ylabel(index)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=200)
    return fig


def plot_heatmap(df, index="GNDVI_median", output=None):
    """
    Plant x visit heatmap: rows = plants, columns = visits, color = median
    of the index for that capture. It is the most compact summary figure
    for the paper -- at a glance you can see which plants are
    systematically lower and whether there is a temporal trend shared by
    all (which would point to weather/illumination, not to cadmium
    specific to one plant).

    The numeric value is annotated in each cell in addition to the color,
    so the figure also works printed in black and white.

    16th round: 4 decimals (with 2, GNDVI 0.4715 and 0.4721 both came out
    as 0.47), SEQUENTIAL single-hue scale adjusted to the real range of the
    data, and text color chosen by the luminance of the cell. It used to be
    `RdYlGn` -- see `palette.py` for why that was wrong.
    """
    palette = _import(BASE / "palette.py", "palette")

    table = df.pivot(index="plant", columns="visit", values=index)
    table = table.sort_index()

    fig, ax = plt.subplots(figsize=(1.6 * len(table.columns) + 2.4,
                                    0.55 * len(table) + 1.5))
    vmin, vmax = np.nanmin(table.values), np.nanmax(table.values)
    im = ax.pcolormesh(table.values, cmap=palette.SEQUENTIAL, vmin=vmin, vmax=vmax,
                       edgecolors=palette.SURFACE, linewidth=1.5)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(table.columns)) + 0.5)
    ax.set_xticklabels(table.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(table.index)) + 0.5)
    ax.set_yticklabels(table.index)

    # annotate each cell with its numeric value -- essential so the figure
    # does not depend only on color
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            val = table.values[i, j]
            if np.isnan(val):
                continue
            rgba = palette.SEQUENTIAL((val - vmin) / (vmax - vmin + 1e-12))
            ax.text(j + 0.5, i + 0.5, f"{val:.4f}", ha="center", va="center",
                    color=palette.text_color(rgba), fontsize=8)

    cb = fig.colorbar(im, ax=ax, label=index, shrink=0.8)
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    ax.set_title(f"{index} by plant and visit")
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=200)
    return fig


def save_alignment_overlay(cube, output_path, band_a="NIR", band_b="RE"):
    """
    VISUAL diagnostic of the co-registration -- more reliable than looking
    only at the ECC correlation number, because a low ECC can be due to
    repetitive texture or to the variable depth of a 3D plant, not always
    to a real misalignment that contaminates the index.

    Overlays band_a on the RED channel and band_b in CYAN (green+blue).
    How to read it:
        - Leaf edges that look GRAY/WHITE -> well aligned.
        - Edges with a RED or CYAN "fringe" attached -> there is a real
          shift between those two bands in that area. That is what really
          tells you whether you should worry or not.

    Typical use -- on an already saved cube, without reprocessing anything:
        cube = np.load("outputs/plant_01_2026-07-20_cube.npy")
        save_alignment_overlay(cube, "outputs/alignment_check.png")
    """
    def normalize(x):
        lo, hi = np.nanpercentile(x, [1, 99])
        return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)

    a = normalize(cube[..., prep.BANDS.index(band_a)])
    b = normalize(cube[..., prep.BANDS.index(band_b)])
    rgb = np.dstack([a, b, b])  # red = band_a, cyan = band_b
    plt.imsave(str(output_path), rgb)
    print(f"Saved: {output_path}  (red={band_a}, cyan={band_b})")


def plot_distribution_boxplot(df, index="GNDVI", output=None,
                              mask_method=None):
    """
    Boxplot of ALL the pixels of `index` of each capture, grouped by plant
    and colored by visit. Unlike the heatmap (which only shows the
    median), this shows the real spread within each photo -- useful for
    judging whether a difference between plants is clear (separated
    boxes) or illusory (heavily overlapping boxes).

    IMPORTANT: this spread is heterogeneity WITHIN an image (variation of
    the canopy, not independent statistical replication). Do not use it to
    compute statistical significance between plants -- for that, the
    correct unit of analysis is the 4 medians per plant (one per visit),
    not the thousands of pixels of each photo.

    Requires process_one_capture() to have saved the files
    <plant>_<visit>_<index>_px.npy under outputs/<method>/pixels/ (it does
    so by default for CI_RE, GNDVI and NDVI). `mask_method` must match the
    one used to generate those files, or it will not find them.
    """
    mask_method = mask_method or paths.DEFAULT_METHOD
    plants = sorted(df["plant"].unique())
    visits = sorted(df["visit"].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(visits)))

    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(plants)), 5))
    width = 0.8 / len(visits)

    for j, visit in enumerate(visits):
        data, positions = [], []
        for i, plant in enumerate(plants):
            px_path = paths.px(plant, visit, index, mask_method)
            if not px_path.exists():
                continue
            data.append(np.load(px_path))
            positions.append(i + (j - len(visits) / 2) * width + width / 2)
        if not data:
            continue
        bp = ax.boxplot(data, positions=positions, widths=width * 0.9,
                        patch_artist=True, showfliers=False)
        for box in bp["boxes"]:
            box.set_facecolor(colors[j])
            box.set_alpha(0.7)
        bp["boxes"][0].set_label(visit)  # one legend entry per visit

    ax.set_xticks(range(len(plants)))
    ax.set_xticklabels(plants, rotation=45, ha="right")
    ax.set_ylabel(f"{index} (distribution of valid pixels)")
    ax.legend(title="Visit", fontsize=8, frameon=False)
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=200)
    return fig


if __name__ == "__main__":
    # ---- USE ----
    #
    # 1) Only once: build the flat fields (see script 01) and save them in
    #    'flat_fields.npz'.
    #
    # 2) Process the whole batch (no_panel mode: relative index, gain +
    #    irradiance read from each TIFF automatically, without needing to
    #    mark any panel):
    # df = process_batch(
    #     data_folder="data",
    #     flat_fields_folder="flat_fields.npz",
    # )
    #
    # 3) Quick look (GNDVI is the main index, see CLAUDE.md):
    # plot_time_series(df, output="outputs/series_GNDVI.png")
    # plot_heatmap(df, output="outputs/heatmap_GNDVI.png")
    # plot_distribution_boxplot(df,
    #                           output="outputs/boxplot_GNDVI.png")
    #
    # In practice this block is not used -- run_pipeline.py does all this
    # (for CI_RE, GNDVI and NDVI) with a single command.
    pass
