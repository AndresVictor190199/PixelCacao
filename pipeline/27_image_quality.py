"""Image diagnostics for the existing RGB campaign, with unchanged masks and model."""
import importlib
import os

os.environ.setdefault("OMP_NUM_THREADS", "6")

import cv2
import numpy as np
import pandas as pd

s24 = importlib.import_module("24_rgb_severity_classifiers")


def check_photo(rec, classifier):
    rgb, mask, crop = s24.load_capture(rec)
    leaf = mask > 0
    interior = cv2.erode(leaf.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if not interior.any():
        raise ValueError(f"No interior pixels for {rec['photo']}")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    raw = rgb[leaf]
    y, yy, x, xx = crop["box"]
    blurred = cv2.GaussianBlur(rgb[y:yy, x:xx], (0, 0), 2.5)

    def severity(image):
        # Exact count weighting avoids repeated predictions for identical colours.
        pixels = image[crop["pm"]].astype(np.int32)
        codes, counts = np.unique(pixels @ [65536, 256, 1], return_counts=True)
        colours = (codes[:, None] >> [16, 8, 0]).astype(np.uint8)
        damaged = classifier.predict("hgb_v2", colours) != s24.GREEN
        return 100 * counts[damaged].sum() / len(raw)

    base, extra = severity(crop["crop"]), severity(blurred)
    return dict(plant=rec["plant"], session=rec["session"], photo=rec["photo"],
                n_leaf_px=len(raw), n_interior_px=interior.sum(),
                leaf_any_zero_pct=100 * (raw == 0).any(axis=1).mean(),
                leaf_any_255_pct=100 * (raw == 255).any(axis=1).mean(),
                laplacian_variance=lap[interior].var(dtype=np.float64),
                hgb_sigma15_pct=base, hgb_sigma25_pct=extra, blur_change_pp=extra - base)


def main():
    if s24.CU.C.BLUR_SIGMA != 1.5:
        raise ValueError("The baseline must use Gaussian sigma 1.5 px")
    classifier = s24.Classifiers()
    classifier.load_hgb(s24.development_masks())
    rows = []
    for rec in s24.photos():
        rows.append(check_photo(rec, classifier))
        print(rec["photo"], flush=True)
    out = s24.paths.rgb_drift("tables") / "image_quality.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
