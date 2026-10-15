"""
22_mission4_ingest.py
=====================
Incorporates Mission 4 (2026-08-04) into `data/` and generates its SAM2
mask DIRECTLY on the native RGB photo, so that scripts 19 and 20 (color
severity) can process it. Script 21 (GNDVI) skips it: there is no NIR.

WHY IT IS A SEPARATE PATH
-------------------------
Mission 4 only has the RGB photo (`*_D.JPG`); the 4 MS bands were not saved
(see CLAUDE.md, "4 visits"). Without the G band there is no RGB->MS
homography, without a cube there is no MS frame and without NIR there is
neither NIR growth nor shadow filter. That is why the M4 mask lives in the
NATIVE RGB FRAME (5280x3956), not in the MS frame (2592x1944) of Missions
1-3. The `shape` key of the .npz says so, and scripts 19/20 detect it by
the absence of `*_MS_G.TIF`.

STEPS
-----
  1. Copies (does not move) each JPG from `raw_data/Mission4_040822026/...`
     to `data/plant_XX/visit_2026-08-04/`. The original DJI name is kept: it
     is the same convention as Missions 1-3 and the scripts look for
     `*_D.JPG`. The photo -> plant mapping is `MISSION_4` of script 16
     (number of stones).
  2. SAM2 with a box prompt on the native photo. The box is NOT the one of
     the plain ExG prior (`11.segment_rgb_sam2`): in M4 there is tan leaf
     with negative ExG and that box fell short (measured: it covered 69 % of
     the foliage of plant_02 and 83 % of plant_05). Nor the one of the
     plain hue-based foliage of 16: it picks up patches at the edges and the
     box spans half the tarp (SAM2 segmented the TARP in 5 of 8). The
     components of the foliage of 16 CONNECTED to the ExG prior are used:
     foliage coverage 94-99 %, score 0.87-0.97.
  3. `prod_sam2` = SAM2 minus blue tarp pixels minus pixels with V < 30. It
     is the analog, without NIR, of what production does in M1-M3 (tarp
     veto + NIR shadow filter): SAM2 fills the pot, whose black soil would
     fall as "necrosis" in 19 and inflate the severity. The raw `sam2` layer
     is saved alongside to allow comparison.

LIMITATION: the M4 mask is NOT methodologically identical to that of M1-M3
(no NIR growth, shadow filter by visible brightness instead of NIR). The
color severities of M4 are comparable as a trend, not to the decimal.

Use (from pipeline/):
    python 22_mission4_ingest.py
"""
import importlib.util
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MR = _import(BASE / "11_rgb_mask.py", "mr")
S16 = _import(BASE / "16_rgb_color_missions.py", "s16")

DATE_M4 = S16.DATE_M4
TARP_H, TARP_S_MIN = (100, 135), 50     # same criterion as the background reference (5th round)
DARK_V_MIN = 30                          # pot soil / deep shadow


def prompt_box(rgb):
    """Box = foliage (green + senescent, script 16) connected to the ExG prior."""
    prior = MR.segment_rgb_exg(rgb)
    foliage = S16.foliage_mask(rgb)
    seed = cv2.dilate(prior.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    closed = cv2.morphologyEx(foliage.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((31, 31), np.uint8))
    n, labels, _, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    connected = [i for i in range(1, n) if seed[labels == i].any()]
    zone = np.isin(labels, connected) | prior
    x, y, w, h = cv2.boundingRect(zone.astype(np.uint8))
    return np.array([x, y, x + w, y + h]), foliage


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pred = MR.sam2_predictor()
    npz_folder = paths.segmentation("masks")
    print(f"=== Mission 4 ingest ({DATE_M4}) -- SAM2 on native RGB ===")
    for plant, name in S16.MISSION_4.items():
        source = S16.M4_DIR / name
        destination_dir = paths.DATA / plant / f"visit_{DATE_M4}"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / name
        if not destination.exists():
            shutil.copy2(source, destination)
        rgb = np.array(Image.open(destination).convert("RGB"))

        box, foliage = prompt_box(rgb)
        pred.set_image(rgb)
        m, score, _ = pred.predict(box=box[None, :], multimask_output=False)
        sam2 = m[0].astype(bool)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        tarp = ((hsv[..., 0] >= TARP_H[0]) & (hsv[..., 0] <= TARP_H[1])
                & (hsv[..., 1] > TARP_S_MIN))
        dark = hsv[..., 2] < DARK_V_MIN
        prod = sam2 & ~tarp & ~dark

        n = max(int(sam2.sum()), 1)
        print(f"  {plant} <- {name} | score {float(score[0]):.3f} | box {box.tolist()} | "
              f"SAM2 {sam2.sum():,} px, covers {100 * (sam2 & foliage).sum() / max(foliage.sum(), 1):.1f} "
              f"% of the foliage | tarp veto {100 * (sam2 & tarp).sum() / n:.2f} % | "
              f"V<{DARK_V_MIN} veto {100 * (sam2 & dark & ~tarp).sum() / n:.2f} % | "
              f"prod_sam2 {prod.sum():,} px")
        np.savez_compressed(npz_folder / f"{plant}_{DATE_M4}_masks.npz",
                            shape=np.array(prod.shape),
                            sam2=np.packbits(sam2), prod_sam2=np.packbits(prod))
    print(f"\nPhotos in {paths.DATA}/plant_XX/visit_{DATE_M4}/, masks in {npz_folder}")


if __name__ == "__main__":
    main()
