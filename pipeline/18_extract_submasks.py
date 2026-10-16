"""
18_extract_submasks.py -- crops PNG sub-images from the ALREADY generated maps.

It only READS images (.png/.tif) from outputs/<method>/maps/ and writes PNGs
to outputs/submasks/. It does not use .npz nor touch any pipeline module.

Flow
  1. Groups the maps by plant and mission (the date in the name,
     YYYY-MM-DD; Mission 1 = earliest date). Expected name:
     plant_XX_YYYY-MM-DD_INDEX.png
  2. Calibration: opens the Mission 1 map and asks with cv2.selectROI for
     the N_BOXES boxes, one by one. The coordinates (x, y, w, h) are saved
     in a JSON and do not have to be drawn again.
  3. Template: Box k of Mission 1 is applied THE SAME in Missions 2 and 3.
  4. Saves real PNGs in
     outputs/submasks/box_0k/<plant>_mission<n>_<index>_box0k.png

Use (from pipeline/):
    python 18_extract_submasks.py
    python 18_extract_submasks.py --recalibrate
"""
import argparse
import json
import re
import sys
from collections import defaultdict

import cv2
import numpy as np

import paths

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
# Folder where the maps (images) ALREADY are.
MAPS_FOLDER = paths.OUTPUTS / "exg" / "maps"
# Output folder (created automatically).
OUTPUT_FOLDER = paths.OUTPUTS / "submasks"
# Indices to crop (the suffix of the name). None = all there are.
INDICES = ("GNDVI",)
# Number of boxes to draw.
N_BOXES = 8
# Accepted input extensions.
EXTENSIONS = {".png", ".tif", ".tiff"}
# "per_plant": the boxes are drawn on Mission 1 of EACH plant
#              (each map is a different plant).
# "global":    they are drawn once on Mission 1 of the first plant and
#              applied to all.
CALIBRATION_MODE = "per_plant"
# Longest side of the calibration window (only reduces what is shown).
MAX_WINDOW = 1100

NAME_RE = re.compile(r"^(?P<plant>.+?)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<index>.+)$")


# --------------------------------------------------------------------------
# READING
# --------------------------------------------------------------------------
def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Could not read {path}")
    return img


def for_display(img):
    """BGR uint8; if there is an alpha channel it is composited over gray to see it well."""
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        background = np.full_like(img[:, :, :3], 90, dtype=np.uint8)
        return (img[:, :, :3] * a + background * (1 - a)).astype(np.uint8)
    return img


def discover():
    """{(plant, index): {date: Path}} with sorted dates."""
    if not MAPS_FOLDER.is_dir():
        sys.exit(f"MAPS_FOLDER does not exist: {MAPS_FOLDER}")
    groups = defaultdict(dict)
    for f in sorted(MAPS_FOLDER.iterdir()):
        if f.suffix.lower() not in EXTENSIONS:
            continue
        m = NAME_RE.match(f.stem)
        if not m:
            print(f"  [warning] unrecognized name, skipped: {f.name}")
            continue
        if INDICES and m["index"] not in INDICES:
            continue
        groups[(m["plant"], m["index"])][m["date"]] = f
    if not groups:
        sys.exit(f"No {sorted(EXTENSIONS)} images of {INDICES} in {MAPS_FOLDER}")
    return {k: dict(sorted(d.items())) for k, d in sorted(groups.items())}


# --------------------------------------------------------------------------
# CALIBRATION
# --------------------------------------------------------------------------
def draw_boxes(vis, boxes, sc):
    vis = vis.copy()
    for i, (x, y, w, h) in enumerate(boxes, 1):
        p1 = (int(x * sc), int(y * sc))
        p2 = (int((x + w) * sc), int((y + h) * sc))
        cv2.rectangle(vis, p1, p2, (0, 200, 255), 2)
        cv2.putText(vis, str(i), (p1[0] + 4, p1[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    return vis


def calibrate(path, label):
    """Asks for N_BOXES with selectROI on the Mission 1 map."""
    img = for_display(read_image(path))
    height, width = img.shape[:2]
    sc = min(1.0, MAX_WINDOW / max(height, width))
    base = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    boxes = []
    win = "Calibration"
    while len(boxes) < N_BOXES:
        k = len(boxes) + 1
        print(f"  [{label}] draw BOX {k}/{N_BOXES} "
              "(ENTER/SPACE confirms, C cancels and repeats)")
        vis = draw_boxes(base, boxes, sc)
        cv2.putText(vis, f"{label}  Box {k}/{N_BOXES}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        x, y, w, h = cv2.selectROI(win, vis, showCrosshair=False)
        if w == 0 or h == 0:
            print("    empty box, repeating")
            continue
        cx = max(0, int(round(x / sc)))
        cy = max(0, int(round(y / sc)))
        cw = min(int(round(w / sc)), width - cx)
        ch = min(int(round(h / sc)), height - cy)
        boxes.append((cx, cy, cw, ch))
        print(f"    box {k}: x={cx} y={cy} w={cw} h={ch}")
    cv2.destroyWindow(win)
    return boxes


def load_or_calibrate(key, m1_path, recalibrate):
    """Boxes of a plant (or the global ones), with a JSON cache.

    The cache is only valid if it was calibrated on an image of the SAME
    size as the current Mission 1; otherwise, the coordinates do not map to
    this image and it is calibrated again (avoids reusing boxes from
    another version of the script)."""
    height, width = read_image(m1_path).shape[:2]
    json_path = OUTPUT_FOLDER / f"boxes_{key}.json"
    if json_path.exists() and not recalibrate:
        data = json.loads(json_path.read_text())
        boxes = [tuple(c) for c in data.get("boxes", [])]
        if len(boxes) == N_BOXES and data.get("size") == [width, height]:
            print(f"  boxes of '{key}' read from {json_path.name}")
            return boxes
        print(f"  [warning] {json_path.name} is from another image "
              f"({data.get('size')} vs {[width, height]}); recalibrating")
    boxes = calibrate(m1_path, key)
    json_path.write_text(json.dumps(
        {"reference": m1_path.name, "size": [width, height],
         "format": "x,y,w,h in pixels of the original image", "boxes": boxes},
        indent=2))
    return boxes


# --------------------------------------------------------------------------
# CROP AND SAVE
# --------------------------------------------------------------------------
def crop_and_save(path, box, destination):
    x, y, w, h = box
    img = read_image(path)
    height, width = img.shape[:2]
    if x + w > width or y + h > height:
        print(f"    [warning] box outside {path.name} ({width}x{height}); clipped to the edge")
    sub = img[y:y + h, x:x + w]
    if sub.size == 0:
        print("    [warning] empty submask, not saved")
        return False
    if not cv2.imwrite(str(destination), sub):
        sys.exit(f"Could not write {destination}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Crops PNG submasks from the existing maps")
    ap.add_argument("--recalibrate", action="store_true",
                    help="ignores the saved JSONs and draws the boxes again")
    args = ap.parse_args()

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    groups = discover()
    print(f"Maps in {MAPS_FOLDER}: {len(groups)} plant/index series, "
          f"{sum(len(d) for d in groups.values())} images")

    global_boxes = None
    total = 0
    for (plant, index), by_date in groups.items():
        dates = list(by_date)
        m1 = by_date[dates[0]]
        print(f"\n== {plant} / {index}: missions {dates} (Mission 1 = {dates[0]}) ==")
        if CALIBRATION_MODE == "global":
            if global_boxes is None:
                global_boxes = load_or_calibrate("global", m1, args.recalibrate)
            boxes = global_boxes
        else:
            boxes = load_or_calibrate(plant, m1, args.recalibrate)

        for n_mission, (date, path) in enumerate(by_date.items(), 1):
            for k, box in enumerate(boxes, 1):
                print(f"  Mission {n_mission} ({date}) | Box {k}: {path.name} {box}")
                folder = OUTPUT_FOLDER / f"box_{k:02d}"
                folder.mkdir(exist_ok=True)
                name = f"{plant}_mission{n_mission}_{index}_box{k:02d}.png"
                total += crop_and_save(path, box, folder / name)
    print(f"\nDone: {total} PNG submasks in {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
