"""
test_saturation.py
==================
Checks whether any band of a specific capture saturated the sensor (values
very close to the 16-bit maximum = 65535), which would invalidate those
pixels regardless of any later correction.

Use (from pipeline/):
    python test_saturation.py                         plant_01, visit 2026-07-20
    python test_saturation.py plant_03 2026-07-14     any other capture
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import tifffile

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths  # noqa: E402

spec = importlib.util.spec_from_file_location("batch", BASE / "05_batch_indices.py")
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


# ============================================================
# Capture to check: plant and visit from the command line
# ============================================================
PLANT = sys.argv[1] if len(sys.argv) > 1 else "plant_01"
VISIT = sys.argv[2] if len(sys.argv) > 2 else "2026-07-20"
CAPTURE_FOLDER = paths.DATA / PLANT / f"visit_{VISIT}"


if __name__ == "__main__":
    prefix = batch.find_prefix(CAPTURE_FOLDER)
    print(f"Prefix: {prefix}\n")

    for band in ["G", "R", "RE", "NIR"]:
        path = CAPTURE_FOLDER / f"{prefix}_{band}.TIF"
        img = tifffile.imread(str(path))
        saturated = int(np.sum(img > 60000))
        pct_saturated = 100 * saturated / img.size
        print(f"{band:3s}: max={int(img.max()):6d}  "
              f"p99.9={np.percentile(img, 99.9):8.0f}  "
              f"pixels>60000={saturated:8d} ({pct_saturated:.2f}%)")

    print("\nIf 'max' is close to 65535 and the % of saturated pixels is "
          "noticeable (not just a handful), there is real saturation that may "
          "be affecting the index in that area.")
