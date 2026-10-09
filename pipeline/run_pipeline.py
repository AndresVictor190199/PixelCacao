"""
run_pipeline.py
===============
Runs the full index pipeline with a single command:

    python run_pipeline.py              # uses the default method (ExG)
    python run_pipeline.py spectral     # or whichever is passed
    python run_pipeline.py sam2

This file is the only one you run directly to COMPUTE INDICES. Scripts
01, 02, 05 and 11 are "libraries" -- running them does nothing visible,
they only define functions; this one calls them in order.

Scripts 06, 07 and 08 (statistics) and 12, 13, 14 (segmentation) are run
separately, also accepting the method as an argument. See README.md at the
root of the workspace for the full map.

WHICH MASK METHOD IT USES
-------------------------
By default `paths.DEFAULT_METHOD`, today "exg", because it won the
comparison of script 12 against an independent color reference:

    method      tarp included      purity    what it is for
    spectral         11.2 %         75.6 %   the historical method; everything
                                             published until 2026-09 uses it
    exg               0.01 %        98.8 %   THIS experiment: leaf pixels
    sam2              3.8 %         85.5 %   future work that needs the plant
                                             OBJECT (canopy area, growth), not
                                             leaf pixels

Each method writes to its own folder (`outputs/<method>/`), so running one
never overwrites the results of another.
"""

import sys
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths


def _import(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


batch = _import(BASE / "05_batch_indices.py", "batch")


# ============================================================
# CONFIGURATION
# ============================================================

# If you did NOT capture reference photos for the flat field (uniform
# surface per band), leave this as None -- the pipeline works anyway.
FLAT_FIELDS_FOLDER = None      # or "flat_fields.npz" if it is ever generated

# The data and output paths are no longer configured here: they live in
# paths.py, which is the single source of truth of the framework.


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else paths.DEFAULT_METHOD
    if method not in paths.METHODS:
        sys.exit(f"unknown method: {method!r}. Valid: {paths.METHODS}")

    print("=" * 64)
    print(f"Processing the full batch   (mask: {method})")
    print(f"  data   : {paths.DATA}")
    print(f"  output : {paths.method(method)}")
    print("=" * 64)

    df = batch.process_batch(flat_fields_folder=FLAT_FIELDS_FOLDER,
                             mask_method=method)

    print("\n" + "=" * 64)
    print("Generating the comparison figures...")
    print("=" * 64)

    # GNDVI is the MAIN comparison index (it does not depend on the RE
    # band, compromised by saturation -- see "Problem A, second pass" in
    # CLAUDE.md). CI_RE and NDVI remain as support/context. All three are
    # plotted in full (series + heatmap + boxplot) so they can be
    # cross-checked.
    for index in ["GNDVI", "CI_RE", "NDVI"]:
        batch.plot_time_series(
            df, index=f"{index}_median",
            output=paths.figure(f"series_{index}", method))
        batch.plot_heatmap(
            df, index=f"{index}_median",
            output=paths.figure(f"heatmap_{index}", method))
        batch.plot_distribution_boxplot(
            df, index=index, mask_method=method,
            output=paths.figure(f"boxplot_{index}", method))

    print(f"\nDone. Everything is in {paths.method(method)}:")
    print("  tables/master_indices.csv      one row per capture (median, IQR,")
    print("                                 pct_RE_saturated_in_mask,")
    print("                                 CI_RE_reliable, mask_method)")
    print("  figures/series_GNDVI.png       MAIN comparison INDEX")
    print("  figures/heatmap_GNDVI.png      plant x visit, annotated")
    print("  figures/boxplot_GNDVI.png      spread within each capture")
    print("  figures/*_CI_RE.png, *_NDVI    support/context")
    print("  maps/                          72 QA maps (8 plants x 3 x 3)")
    print("  pixels/                        72 arrays of valid pixels")
    print("\nNext step (statistics):")
    print(f"  python 07_full_metrics.py {method}")
    print(f"  python 06_advanced_statistics.py {method}")
    print(f"  python 08_metric_figures.py {method}")
