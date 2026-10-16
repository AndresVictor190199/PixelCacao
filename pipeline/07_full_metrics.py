"""
07_full_metrics.py
==================
A single pass over the 24 cubes that computes, for the 8 indices at once:

  - Full descriptive statistics per capture (mean, variance, min, max,
    percentiles, outliers by Tukey's criterion, skewness, kurtosis, CV).
    `master_indices.csv` only has median + IQR; this completes it.
  - Cross-correlation between indices, at PIXEL level and at CAPTURE level,
    with R^2 -- to know which of the 8 provide independent information and
    which are redundant with each other.
  - Incidence and severity (plant-pathology metrics adapted to pixels):
    "what fraction of the canopy is affected" and "how affected it is",
    which are two different things the median merges into one number.
  - Spatial autocorrelation (Moran's I) on the index map: it distinguishes
    a CLUSTERED pattern (real stress, which affects whole leaves) from a
    SCATTERED one (pixel noise).

Why a single pass: each cube is 161 MB and there are 24. Loading them once
and computing everything at once avoids rereading them for each metric.

Outputs (in outputs/<method>/tables/):
    full_metrics.csv              24 captures x 8 indices, ~25 statistics
    pixel_correlation.csv         R^2 matrix between indices, pixel level
    capture_correlation.csv       R^2 matrix between indices, capture level
    incidence_severity.csv        incidence/severity per capture
    _pixel_sample.npz             paired subsample for the figures

Requirements: numpy, pandas, scipy, opencv, scikit-image
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths

DATA = paths.DATA


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


seg = _import(BASE / "02_mask_and_indices.py", "seg")
batch = _import(BASE / "05_batch_indices.py", "batch")
mr = _import(BASE / "11_rgb_mask.py", "mr")

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]
INDEX_ORDER = ["GNDVI", "NDVI", "NDRE", "CI_RE", "CI_green", "CVI", "RE_R", "MSR_RE"]
CONTROLS = ["plant_01", "plant_06"]

DOSE = {"plant_01": 0.0, "plant_02": 0.5, "plant_03": 1.0, "plant_04": 1.5,
        "plant_05": 3.0, "plant_06": 0.0, "plant_07": 1.5, "plant_08": 3.0}
VARIETY = {"plant_01": "Nacional", "plant_02": "Nacional", "plant_03": "Nacional",
           "plant_04": "Nacional", "plant_05": "Nacional",
           "plant_06": "CCN51", "plant_07": "CCN51", "plant_08": "CCN51"}

N_SAMPLE = 40000   # pixels per capture kept for correlation/figures
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------
# STEP 7.1 - FULL DESCRIPTIVE STATISTICS
# --------------------------------------------------------------------------

def describe(a):
    """
    ~25 statistics of a pixel distribution.

    On min/max: in a distribution of ~500 thousand pixels the minimum and
    the maximum are almost always edge or noise pixels, not representative
    values. They are reported because they were requested, but p01 and p99
    go next to them, which are the ROBUST extremes -- those can be
    interpreted.

    On outliers: Tukey's criterion is used (outside Q1-1.5*IQR or
    Q3+1.5*IQR). With hundreds of thousands of pixels there will always be
    many; the number does NOT mean "errors", it means how much mass lives
    in the tails.
    """
    q = np.percentile(a, [1, 5, 25, 50, 75, 95, 99])
    iqr = q[4] - q[2]
    low_val, high_val = q[2] - 1.5 * iqr, q[4] + 1.5 * iqr
    n_out_low = int((a < low_val).sum())
    n_out_high = int((a > high_val).sum())
    return {
        "n_pixels": a.size,
        "mean": a.mean(), "median": q[3],
        "variance": a.var(ddof=1), "sd": a.std(ddof=1),
        "min": a.min(), "max": a.max(),
        "p01": q[0], "p05": q[1], "p25": q[2], "p75": q[4], "p95": q[5], "p99": q[6],
        "iqr": iqr, "range": a.max() - a.min(), "range_p01_p99": q[6] - q[0],
        "low_outlier_fence": low_val, "high_outlier_fence": high_val,
        "n_low_outliers": n_out_low, "n_high_outliers": n_out_high,
        "pct_outliers": 100 * (n_out_low + n_out_high) / a.size,
        "skewness": stats.skew(a), "kurtosis": stats.kurtosis(a),
        "mad": np.median(np.abs(a - q[3])),
        "cv": a.std(ddof=1) / a.mean() if a.mean() != 0 else np.nan,
        "standard_error_mean": a.std(ddof=1) / np.sqrt(a.size),
    }


# --------------------------------------------------------------------------
# STEP 7.2 - SPATIAL AUTOCORRELATION (Moran's I)
# --------------------------------------------------------------------------

def moran_i(index_map, mask, block=16, min_coverage=0.5):
    """
    Moran's I on a coarsened version of the index map.

    What it is for here: it separates two scenarios that the standard
    deviation does NOT distinguish.
      - Real physiological stress: affects leaves or whole leaves -> the
        low values end up spatially CLUSTERED -> high I (close to 1).
      - Sensor or mask noise: low values SCATTERED at random over the whole
        canopy -> I close to 0.

    It is computed on blocks of `block` px (mean inside the block, only
    blocks with at least `min_coverage` of mask) for two reasons: it is
    much cheaper than pixel by pixel, and at pixel scale the
    autocorrelation mostly measures optical blur, not biology.

    Rook-type neighborhood (4 neighbors). Returns NaN if < 30 blocks remain.
    """
    h, w = index_map.shape
    hb, wb = h // block, w // block
    m = np.where(mask, index_map, np.nan)[:hb * block, :wb * block]
    m = m.reshape(hb, block, wb, block)
    cov = mask[:hb * block, :wb * block].reshape(hb, block, wb, block)
    cov = cov.mean(axis=(1, 3))
    with np.errstate(invalid="ignore"):
        grid = np.nanmean(m, axis=(1, 3))
    grid[cov < min_coverage] = np.nan

    val = grid[np.isfinite(grid)]
    if val.size < 30:
        return np.nan
    z = grid - val.mean()
    z_fin = np.nan_to_num(z, nan=0.0)
    ok = np.isfinite(grid).astype(float)

    num = w_sum = 0.0
    for dy, dx in [(0, 1), (1, 0)]:                       # non-repeated pairs
        a = z_fin[:hb - dy, :wb - dx] * ok[:hb - dy, :wb - dx]
        b = z_fin[dy:, dx:] * ok[dy:, dx:]
        pairs = ok[:hb - dy, :wb - dx] * ok[dy:, dx:]
        num += 2 * (a * b).sum()                          # x2: the neighborhood is symmetric
        w_sum += 2 * pairs.sum()
    den = (z_fin[np.isfinite(grid)] ** 2).sum()
    if den == 0 or w_sum == 0:
        return np.nan
    return (val.size / w_sum) * (num / den)


# --------------------------------------------------------------------------
# STEP 7.3 - MAIN PASS
# --------------------------------------------------------------------------

def full_pass(mask_method="spectral"):
    """
    mask_method : "spectral" (default, as before) / "exg" / "sam2".
    With "exg" or "sam2" the mask comes from mr.mask_from_rgb() (script 11)
    instead of seg.leaf_mask() -- see the comparison of script 12 before
    treating the "sam2" numbers as final (it fills gaps between leaves
    with pot/soil/shadow).
    """
    captures_info = None
    if mask_method != "spectral":
        captures_info = {(t["plant"], t["visit"]): t for t in batch.list_captures(DATA)}

    rows, samples = [], {}
    for plant in PLANTS:
        for visit in VISITS:
            cube = np.load(paths.cube(plant, visit))
            indices = seg.compute_indices(cube)
            if mask_method == "spectral":
                mask = seg.leaf_mask(cube)
            else:
                t = captures_info[(plant, visit)]
                mask, _ = mr.mask_from_rgb(t["folder"], t["prefix"], cube,
                                           method=mask_method)

            # PAIRED subsample: the same pixels for the 8 indices, which is
            # what makes the cross-correlation between them valid
            ys, xs = np.where(mask)
            fin = np.ones(ys.size, dtype=bool)
            for ind in INDEX_ORDER:
                fin &= np.isfinite(indices[ind][ys, xs])
            ys, xs = ys[fin], xs[fin]
            sel = RNG.choice(ys.size, min(N_SAMPLE, ys.size), replace=False)
            samples[f"{plant}_{visit}"] = np.column_stack(
                [indices[ind][ys[sel], xs[sel]] for ind in INDEX_ORDER]).astype(np.float32)

            for ind in INDEX_ORDER:
                a = indices[ind][mask]
                a = a[np.isfinite(a)]
                row = {"plant": plant, "visit": visit, "vegetation_index": ind,
                       "variety": VARIETY[plant], "dose_ug_L": DOSE[plant]}
                row.update(describe(a))
                if ind in ("GNDVI", "NDVI", "CI_RE"):
                    row["moran_i"] = moran_i(indices[ind], mask)
                rows.append(row)
            print(f"  {plant} {visit}: {int(mask.sum()):,} mask px")
    return pd.DataFrame(rows), samples


# --------------------------------------------------------------------------
# STEP 7.4 - CROSS-CORRELATION BETWEEN INDICES
# --------------------------------------------------------------------------

def r2_matrix(M, labels):
    """R^2 (squared Pearson) between each pair of columns."""
    R = np.corrcoef(M, rowvar=False)
    return pd.DataFrame(R ** 2, index=labels, columns=labels), pd.DataFrame(
        R, index=labels, columns=labels)


# --------------------------------------------------------------------------
# STEP 7.5 - INCIDENCE AND SEVERITY
# --------------------------------------------------------------------------

def incidence_severity(samples, index="GNDVI"):
    """
    Adaptation of the classic plant-pathology metrics to pixel data.

    In a disease study two different things are counted:
        incidence = what PROPORTION of the units is affected
        severity  = how affected each of the affected ones is
    A disease index combines them (incidence x severity).

    Here the "unit" is the leaf pixel:
        threshold  = percentile 25 of the pixels of the 2 CONTROL plants of
                     THAT SAME mission
        incidence  = % of the plant's pixels below the threshold
        severity   = how far below they are, in %, those that are below
        index      = incidence x severity / 100

    Two important decisions:
      - The threshold is recomputed PER MISSION. That discounts the
        illumination effect (already documented as common to the 8 plants)
        just as centering by mission does, and makes the 3 visits
        comparable.
      - It is a scale RELATIVE to the controls of this experiment, not an
        absolute physiological threshold. Without a calibration panel no
        such absolute threshold exists. It serves to rank plants among
        themselves, not to say "this plant is sick".
    """
    col = INDEX_ORDER.index(index)
    rows = []
    for visit in VISITS:
        ref = np.concatenate([samples[f"{c}_{visit}"][:, col] for c in CONTROLS])
        threshold = np.percentile(ref, 25)
        for plant in PLANTS:
            a = samples[f"{plant}_{visit}"][:, col]
            below = a[a < threshold]
            inc = 100 * below.size / a.size
            sev = 100 * np.mean((threshold - below) / threshold) if below.size else 0.0
            rows.append({"plant": plant, "visit": visit, "vegetation_index": index,
                         "variety": VARIETY[plant], "dose_ug_L": DOSE[plant],
                         "control_p25_threshold": threshold,
                         "incidence_pct": inc, "severity_pct": sev,
                         "impact_index": inc * sev / 100})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mask_method = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_METHOD

    print("=" * 66)
    print(f"Full metrics: 24 captures x 8 indices, a single pass "
          f"(mask: {mask_method})")
    print("=" * 66)

    df, samples = full_pass(mask_method)
    df.to_csv(paths.table("full_metrics", mask_method), index=False)
    print(f"\nfull_metrics.csv [{mask_method}]: {len(df)} rows "
          f"({df.n_pixels.sum():,} pixels summarized)")

    np.savez_compressed(paths.tables(mask_method) / "_pixel_sample.npz",
                        order=np.array(INDEX_ORDER), **samples)

    M = np.vstack([samples[k] for k in samples])
    r2_px, r_px = r2_matrix(M, INDEX_ORDER)
    r2_px.to_csv(paths.table("pixel_correlation", mask_method))
    print(f"\npixel_correlation.csv [{mask_method}]: R^2 over {M.shape[0]:,} pixels")

    piv = df.pivot_table(index=["plant", "visit"], columns="vegetation_index",
                         values="mean")[INDEX_ORDER]
    r2_cp, r_cp = r2_matrix(piv.values, INDEX_ORDER)
    r2_cp.to_csv(paths.table("capture_correlation", mask_method))
    print(f"capture_correlation.csv [{mask_method}]: R^2 over the 24 means per capture")

    ins = pd.concat([incidence_severity(samples, i) for i in ("GNDVI", "NDVI", "CI_RE")])
    ins.to_csv(paths.table("incidence_severity", mask_method), index=False)
    print(f"incidence_severity.csv [{mask_method}]: incidence / severity / impact")

    print("\n--- R^2 with GNDVI (pixel level) ---")
    for ind in INDEX_ORDER:
        if ind != "GNDVI":
            print(f"  GNDVI vs {ind:9s}: R^2 = {r2_px.loc['GNDVI', ind]:.3f}")

    print("\n--- Moran's I (spatial clustering), average per index ---")
    for ind in ("GNDVI", "NDVI", "CI_RE"):
        v = df[df["vegetation_index"] == ind].moran_i.dropna()
        print(f"  {ind:6s}: {v.mean():.3f}  (range {v.min():.3f} to {v.max():.3f})")

    print("\nDone.")
