"""Does the place of the floor region matter? Run after script 25.

Script 25 takes the neutral reference from the largest grey region of each photo.
The tarpaulin splits the visible floor into an upper and a lower strip, so that
region can be either of them, and between sessions the ladder may stand on another
part of the concrete. This script measures both facts and their effect:

1. floor_strips.csv: which strip each photo used, and the colour of both strips.
2. floor_texture_matches.csv: SIFT matches of the floor texture between photos.
   Many consistent matches mean the same physical piece of floor.
3. floor_same_place.csv: colour difference of the upper strip between the trays of
   one session, where the matches show that the piece of floor is the same.
4. floor_strip_q95.csv: Q95 of every classifier with the gains taken from the upper
   strip, or from the lower strip, in all photos. Same pixels and models as script 25.
"""
import importlib.util
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
import pandas as pd

import paths


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


drift = _import(paths.BASE / "25_drift_sensitivity_mdc.py", "drift")
TABLES = paths.rgb_drift("tables")
STRIPS = {"upper": (0.0, 0.10), "lower": (0.93, 1.0)}      # rows, as a share of the photo height
COLUMNS = (0.15, 0.85)                                     # leaves out the ladder and the dark corners
RATIO, RANSAC_PX, MIN_INLIERS = 0.75, 8.0, 100
WORKERS = 5


def floor_pixels(img, plant):
    """Pixels with the colour limits of script 25, anywhere in the photo."""
    near = cv2.dilate(plant.astype(np.uint8), np.ones((drift.PLANT_MARGIN,) * 2, np.uint8)) > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (~near) & (hsv[..., 1] < drift.NEUTRAL_S_MAX) & (hsv[..., 2] >= drift.NEUTRAL_V[0]) & \
        (hsv[..., 2] <= drift.NEUTRAL_V[1])


def measure_photo(rec):
    cv2.setNumThreads(4)
    img, mask, _ = drift.S24.load_capture(rec)
    H, W = mask.shape
    region, _ = drift.reference_masks(img, mask > 0)
    rows = np.nonzero(region)[0]
    out = dict(plant=rec["plant"], session=rec["session"],
               region_in_upper_third_pct=100 * float((rows < H / 3).mean()),
               region_in_lower_third_pct=100 * float((rows > 2 * H / 3).mean()))
    grey = floor_pixels(img, mask > 0)
    luma = cv2.createCLAHE(3, (16, 16)).apply(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    cols = slice(int(COLUMNS[0] * W), int(COLUMNS[1] * W))
    lin, feats = {}, {}
    for name, (a, b) in STRIPS.items():
        rows = slice(int(a * H), int(b * H))
        px = img[rows, cols][grey[rows, cols]]
        if len(px) < drift.MIN_REF_PX:
            raise ValueError(f"Insufficient {name} strip in {rec['photo']}")
        lin[name] = drift.median_linear(px)
        inside = cv2.erode(grey[rows].astype(np.uint8), np.ones((9, 9), np.uint8)) * 255
        kp, desc = cv2.SIFT_create(6000, contrastThreshold=0.02).detectAndCompute(luma[rows], inside)
        feats[name] = np.float32([k.pt for k in kp]), desc
        out.update({f"{name}_px": len(px), **{f"{name}_{c}": v for c, v in zip("Lab", drift.lab1(lin[name]))}})
    out["strips_dE"] = drift.delta_e(lin["upper"], lin["lower"])
    return out, lin, feats


def match(fa, fb):
    """(matches, matches consistent with one shift and rotation, median shift in px)."""
    (p, d), (q, e) = fa, fb
    if d is None or e is None or min(len(d), len(e)) < 20:
        return 0, 0, np.nan
    cv2.setRNGSeed(0)
    pairs = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64)).knnMatch(d, e, k=2)
    good = [m for m, n in pairs if m.distance < RATIO * n.distance]
    if len(good) < 8:
        return len(good), 0, np.nan
    a, b = p[[m.queryIdx for m in good]], q[[m.trainIdx for m in good]]
    model, keep = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
    if model is None:
        return len(good), 0, np.nan
    keep = keep.ravel() > 0
    return len(good), int(keep.sum()), float(np.median(np.linalg.norm((b - a)[keep], axis=1)))


def texture_table(feats):
    trays = sorted({p for p, _ in feats})
    jobs = [("same session, next tray", (p, s), (q, s)) for s in drift.SESSION_ORDER for p, q in zip(trays, trays[1:])]
    jobs += [("same tray, other session", (p, a), (p, b)) for p in trays for a, b in combinations(drift.SESSION_ORDER, 2)]
    rows = []
    for kind, a, b in jobs:
        for strip in STRIPS:
            good, keep, shift = match(feats[a][strip], feats[b][strip])
            same = keep >= MIN_INLIERS
            rows.append(dict(comparison=kind, plant_a=a[0], session_a=a[1], plant_b=b[0], session_b=b[1], strip=strip,
                             matches=good, consistent=keep, shift_px=shift if same else np.nan, same_floor=same))
    return pd.DataFrame(rows)


def strip_gains(lin):
    """The 96 ordered session pairs of script 25, with the reference taken from one strip."""
    trays = sorted({p for p, _ in lin})
    return {s: np.array([lin[p, b][s] / lin[p, a][s] for p in trays for a, b in permutations(drift.SESSION_ORDER, 2)])
            for s in STRIPS}


_CLF = None


def _start():
    global _CLF
    _CLF = drift.S24.build(verbose=False)


def score_photo(job):
    rec, gains = job
    cap = drift.measure(rec)
    base = drift.severities(_CLF, cap, np.ones((1, 3)))
    return {s: np.abs(drift.severities(_CLF, cap, g) - base) for s, g in gains.items()}


def main():
    recs = list(drift.S24.photos())
    with ProcessPoolExecutor(WORKERS) as pool:
        measured = list(pool.map(measure_photo, recs))
    strips = pd.DataFrame([m[0] for m in measured])
    lin = {(r["plant"], r["session"]): m[1] for r, m in zip(recs, measured)}
    feats = {(r["plant"], r["session"]): m[2] for r, m in zip(recs, measured)}
    texture = texture_table(feats)
    trays = sorted({p for p, _ in lin})
    same = pd.DataFrame([dict(session=s, plant_a=p, plant_b=q, upper_dE=drift.delta_e(lin[p, s]["upper"], lin[q, s]["upper"]))
                         for s in drift.SESSION_ORDER for p, q in combinations(trays, 2)])
    print(texture.groupby(["comparison", "strip"]).agg(pairs=("same_floor", "size"), same=("same_floor", "sum"),
                                                       least=("consistent", "min"), most=("consistent", "max"),
                                                       shift=("shift_px", "max")).to_string(), flush=True)
    print("upper against lower strip, dE:", strips.strips_dE.describe().round(2).to_dict(), flush=True)
    print("same piece of floor, other tray, dE:", same.upper_dE.describe().round(2).to_dict(), flush=True)

    gains = strip_gains(lin)
    with ProcessPoolExecutor(WORKERS, initializer=_start) as pool:
        kappa = list(pool.map(score_photo, [(r, gains) for r in recs]))
    published = pd.read_csv(TABLES / "mdc95.csv").set_index("method")["mdc95"]
    q95 = pd.DataFrame([dict(method=m, strip=s, q95=float(np.percentile(np.stack([k[s][i] for k in kappa]), 95)),
                             q95_script25=float(published[m]))
                        for i, m in enumerate(drift.METHODS) for s in STRIPS])
    print(q95.pivot(index="method", columns="strip", values="q95").join(published).round(3).to_string(), flush=True)
    for name, table in (("floor_strips", strips), ("floor_texture_matches", texture),
                        ("floor_same_place", same), ("floor_strip_q95", q95)):
        table.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    main()
