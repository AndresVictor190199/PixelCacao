"""
Grid-point labeller: blind reference labels for the RGB severity paper.

Three annotators label the same randomly placed points on held-out photos,
independently and with no mask or classifier output on screen. Their votes
become the reference for the accuracy test (Plant Methods paper, ground-truth
protocol). The sibling labeller (sam_cacao_labeler_3class.py) paints whole
masks; this tool asks one question per point and never loads a mask in the
labelling window, so blindness holds by construction.

Commands (run from this folder):

    # 1. build the point sets (deterministic; refused once anyone has labelled)
    py grid_point_labeler.py generate --set calibration
    py grid_point_labeler.py generate --set heldout

    # 2. label (one window, images and points in a per-annotator random order)
    py grid_point_labeler.py annotate --annotator Sebastian --set calibration
    py grid_point_labeler.py annotate --annotator Sebastian --set heldout
    py grid_point_labeler.py annotate --annotator Victor --set heldout --session repeat

    # 3. progress of everybody (counts and minutes only, never labels)
    py grid_point_labeler.py status

    # 4. calibration feedback: your calibration points against the corrected
    #    masks of boxes 1-4 (refused for the held-out set)
    py grid_point_labeler.py calibrate --annotator Sebastian

    # 5. a note on a submitted image (appended; the labels stay locked)
    py grid_point_labeler.py comment --annotator Sebastian --set heldout \
        --image DJI_20260804114346_0006_D --text "p042: stem, not leaf"

Point sampling (generate). A regular grid with GRID_STEP px spacing and a
random offset is laid over the photo, so points are at least GRID_STEP px
apart and every pixel has the same chance of being a node. Each node is
assigned to one stratum of the reference mask: green, yellow, brown leaf,
near background (within NEAR_PX px of the leaf mask) or far background. A
fixed number of nodes is drawn from each stratum (ALLOCATION; when a stratum
is too small all its nodes are taken and the rest is given to the others).
The design weight of a point, N_h(pixels) / n_h, turns any per-point metric
back into a whole-image estimate (stratified estimator). The held-out sets
are stratified on the automatic HGB v2 mask (outputs/masks), the calibration
sets on the corrected masks (masks_3class/.../annotators/Gissel). Seed:
SEED + CRC32(photo stem), so every set is reproducible.

Blindness. The file an annotator's window reads (pointsets/<set>/<stem>.csv)
holds only point_id, x and y, in shuffled order. Strata and weights are kept
apart in design/<set>/<stem>.design.csv, for the analysis only.

Five answers per point: healthy (G/1), chlorotic (Y/2), necrotic (D/3),
uncertain (U/4), not leaf (X/5). The letters G/D/Y are those of the mask
labeller. Labels are saved after every answer (draft). Submitting an image
locks it: the files become read-only and later notes go through 'comment'.
Each point keeps its dwell time; each image keeps its sittings, active and
wall time, and the screen used. The timer runs only while the window is
active and not paused: it starts when an image opens, stops on P, when the
window loses focus, or after IDLE_PAUSE_S seconds without a key press or
click (the idle seconds are not counted), and ends when the image is
submitted.

Folders (under grid_points/):
    heldout_images.txt, calibration_images.txt   which photos (edit, then generate)
    criteria.md                                  class criteria, shown with F1
    pointsets/<set>/<stem>.csv, manifest.json    what the window reads
    design/<set>/<stem>.design.csv               strata and weights (analysis only)
    annotations/<set>/<session>/<annotator>/<stem>.csv / .json
    calibration/<annotator>_<session>.csv        calibration feedback
"""

import argparse
import csv
import hashlib
import json
import os
import re
import stat
import sys
import time
import zlib
from datetime import datetime, timezone

import cv2
import numpy as np

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:          # generate / status / calibrate still work
    QtWidgets = None

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO_ROOT = os.path.join(HERE, "plant_dataset")
AUTO_MASK_ROOT = os.path.join(HERE, "outputs", "masks")
CORRECTED_MASK_ROOT = os.path.join(HERE, "masks_3class")
CORRECTED_ANNOTATOR = "Gissel"
GRID_ROOT = os.path.join(HERE, "grid_points")

TOOL_VERSION = "1.1"     # 1.1: automatic pause after IDLE_PAUSE_S without input
SEED = 20261209
IDLE_PAUSE_S = 60       # no key press or click for this long -> automatic pause, idle time not counted
GRID_STEP = 10          # px between grid nodes = minimum distance between points
NEAR_PX = 25            # width of the near-background band around the leaf mask

# mask classes (as in the mask labeller and autolabel_color_hsv_v2.py)
MASK_BG, MASK_GREEN, MASK_BROWN, MASK_YELLOW = 0, 1, 2, 3

STRATA = ("green", "yellow", "brown", "near_bg", "far_bg")
# order in which a shortfall of one stratum is handed to the others
REALLOCATION_ORDER = ("green", "near_bg", "brown", "yellow", "far_bg")

SETS = {
    "heldout": dict(
        image_list="heldout_images.txt", reference="automatic",
        allocation=dict(green=45, yellow=35, brown=35, near_bg=25, far_bg=10)),
    "calibration": dict(
        image_list="calibration_images.txt", reference="corrected",
        allocation=dict(green=20, yellow=14, brown=14, near_bg=8, far_bg=4)),
}

# answer key -> (label, text on the button)
LABELS = ("healthy", "chlorotic", "necrotic", "uncertain", "not_leaf")
LABEL_TEXT = {"healthy": "Healthy", "chlorotic": "Chlorotic", "necrotic": "Necrotic",
              "uncertain": "Uncertain", "not_leaf": "Not leaf"}
LABEL_KEYS = {"healthy": ("G", "1"), "chlorotic": ("Y", "2"), "necrotic": ("D", "3"),
              "uncertain": ("U", "4"), "not_leaf": ("X", "5")}
# what a corrected-mask class should be called (calibration only)
MASK_TO_LABEL = {MASK_GREEN: "healthy", MASK_YELLOW: "chlorotic",
                 MASK_BROWN: "necrotic", MASK_BG: "not_leaf"}

VIEW_HALVES = (16, 32, 48, 72, 120)     # half-width (source px) of the zoomed crop
VIEW_HALF_DEFAULT = 48
VIEW_BACKGROUND = "#606060"             # neutral grey around the crop

POINT_COLUMNS = ("point_id", "x", "y", "label", "order_index", "dwell_s", "visits",
                 "changes", "first_label_utc", "last_label_utc", "view_half")

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")

DEFAULT_IMAGE_LISTS = {
    "heldout_images.txt": """\
# Held-out photos for the grid-point reference (boxes 5-8, never used to tune anything).
# PROPOSAL from the paper plan (rev 2): Victor to confirm before 'generate --set heldout'.
# One photo per line: <plant> <visit date>. Lines starting with # are ignored.
# Editing this list after anyone has labelled is refused by 'generate'.
plant_05 2026-08-04
plant_06 2026-08-04
plant_07 2026-08-04
plant_08 2026-08-04
plant_06 2026-07-14
plant_08 2026-07-20
""",
    "calibration_images.txt": """\
# Calibration photos (boxes 1-4 only: they have corrected masks to compare with).
# Never put a held-out photo here.
plant_01 2026-08-04
plant_04 2026-07-14
""",
}

DEFAULT_CRITERIA = """\
# Point classes - agreed rule (2026-12-09)

Label the single pixel inside the small square. Judge its colour against the
healthy green **of the same leaf in the same photo**, never against other
photos: the light changes between sessions. Zoom out (-) and the context view
help you see the whole leaf.

## Decide in this order: the first answer that fits is the label

1. **Not leaf (X / 5)**: the pixel is not on a leaf blade: tarp, pot, soil,
   concrete, stem, petiole, or a hole in the leaf. A dead leaf lying on the
   tarp *is* leaf: answer by its colour. Stems are narrow, round and of even
   width; leaves are flat and show veins.
2. **Uncertain (U / 4)**: you cannot see the tissue:
   - glare (a smooth bright sheen with soft edges and no texture);
   - a shadow so dark that no colour can be read;
   - a blurred pixel that mixes two classes.

   Use it only for points you truly cannot decide, not for points that are
   merely hard.
3. **Necrotic (D / 3)**: dead tissue.
   - Colours: brown, red-brown, tan, beige, straw, cream, bleached white, or
     dull olive-khaki.
   - Usually dry, papery, matte, cracked, curled or torn, often with a
     darker rim.
   - Short form: *it has lost the green and it is NOT clearly yellow*.
4. **Chlorotic (Y / 2)**: living tissue that lost its green and is clearly
   yellow.
   - Lemon, golden or lime-yellow, clearly yellower than the healthy green of
     the same leaf.
   - Smooth and intact, with the same texture as living leaf.
   - Yellow halos around spots and yellowing between veins count.
5. **Healthy (G / 1)**: green, in any shade. Sunlit, light, dark or in
   shadow (a shadow keeps the same green, only darker), and the normally
   paler midrib and veins.

## The three hard calls

- **Pale tissue: chlorotic or necrotic?** Saturated yellow (lemon, golden,
  lime) is chlorotic. Washed-out or brownish (cream, beige, straw, tan,
  whitish) is necrotic.
- **Dark tissue: healthy or necrotic?** If it has the same green hue as the
  leaf beside it and its edge follows the outline of a shadow, it is healthy.
  If its hue is browner or more olive than the green beside it and its edge
  follows a lesion or the leaf margin, it is necrotic. If it is too dark to
  see a hue, it is uncertain.
- **Light green: healthy or chlorotic?** Chlorotic only if it is clearly
  yellower than the healthy parts of that leaf. Just brighter or sunlit is
  healthy.

## Why this rule

Chlorotic tissue is alive: it has lost chlorophyll and shows its yellow
pigments. Once tissue dies and dries, the yellow fades and turns brown, so
washed-out or brownish tissue counts as dead. A separate "dull" class would
break the three-class comparison of the paper.

## Rules while labelling

- Label alone. Do not look at another annotator's labels before you submit.
- Do not change screen brightness, contrast or night-light settings during a
  session.
- Pause (P) when you stop. The timer also stops when the window loses focus,
  and after one minute without a key press or click.
- After submitting, use the 'comment' command for any mistake you notice.

## Examples (boxes 1-4; left: what the window shows, right: a wider view)

Look-alikes first: the same question, two different answers.

![contrast](atlas/atlas_contrast.jpg)

Healthy

![healthy](atlas/atlas_healthy.jpg)

Chlorotic

![chlorotic](atlas/atlas_chlorotic.jpg)

Necrotic: typical brown

![necrotic_typical](atlas/atlas_necrotic_typical.jpg)

Necrotic: pale (cream, beige, straw, bleached)

![necrotic_pale](atlas/atlas_necrotic_pale.jpg)

Necrotic: dull dark (olive-khaki, dark brown)

![necrotic_dull_dark](atlas/atlas_necrotic_dull_dark.jpg)

Not leaf

![not_leaf](atlas/atlas_not_leaf.jpg)

Uncertain

![uncertain](atlas/atlas_uncertain.jpg)
"""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rgb(path):
    """Photo as uint8 RGB (unicode-safe path)."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path):
    data = np.fromfile(path, dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise SystemExit(f"cannot read mask: {path}")
    if m.ndim == 3:
        m = m[..., 0]
    return m.astype(np.uint8)


def write_atomic(path, text):
    """Write via a temporary file. On a network share Windows can refuse the
    rename for a moment right after the previous write; retry, then fall back
    to a direct write so an answer is never lost."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if os.path.exists(path) and not os.access(path, os.W_OK):
                os.remove(tmp)
                raise                       # a locked (submitted) file: never overwrite
            time.sleep(0.05 * (attempt + 1))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.remove(tmp)


def make_writable(path):
    if os.path.exists(path):
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def make_read_only(path):
    os.chmod(path, stat.S_IREAD)


def ensure_defaults():
    """Write the image lists and criteria the first time (never overwrites)."""
    os.makedirs(GRID_ROOT, exist_ok=True)
    for name, text in DEFAULT_IMAGE_LISTS.items():
        p = os.path.join(GRID_ROOT, name)
        if not os.path.exists(p):
            write_atomic(p, text)
    p = os.path.join(GRID_ROOT, "criteria.md")
    if not os.path.exists(p):
        write_atomic(p, DEFAULT_CRITERIA)


def check_name(kind, value):
    if not NAME_RE.match(value or ""):
        raise SystemExit(f"invalid {kind} '{value}': letters, digits, _ or -, starting with a letter")
    return value


def pointset_dir(set_name):
    return os.path.join(GRID_ROOT, "pointsets", set_name)


def design_dir(set_name):
    return os.path.join(GRID_ROOT, "design", set_name)


def annotation_dir(set_name, session, annotator):
    return os.path.join(GRID_ROOT, "annotations", set_name, session, annotator)


def read_image_list(set_name):
    path = os.path.join(GRID_ROOT, SETS[set_name]["image_list"])
    if not os.path.exists(path):
        raise SystemExit(f"missing image list: {path}")
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2 or not re.match(r"^plant_\d\d$", parts[0]) \
                    or not re.match(r"^\d{4}-\d\d-\d\d$", parts[1]):
                raise SystemExit(f"{path}:{n}: expected '<plant_XX> <YYYY-MM-DD>', got '{line}'")
            items.append(tuple(parts))
    if len(set(items)) != len(items):
        raise SystemExit(f"{path}: a photo is listed twice")
    return items


def find_photo(plant, visit):
    folder = os.path.join(PHOTO_ROOT, plant, f"visit_{visit}")
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".jpg", ".jpeg"))) if os.path.isdir(folder) else []
    if len(files) != 1:
        raise SystemExit(f"expected exactly one photo in {folder}, found {len(files)}")
    return os.path.join(folder, files[0])


def reference_mask_path(set_name, plant, stem):
    if SETS[set_name]["reference"] == "automatic":
        return os.path.join(AUTO_MASK_ROOT, plant, "dataset", "masks", stem + "_mask.tif")
    return os.path.join(CORRECTED_MASK_ROOT, plant, "dataset", "annotators",
                        CORRECTED_ANNOTATOR, "masks", stem + "_mask.tif")


def annotations_exist(set_name):
    root = os.path.join(GRID_ROOT, "annotations", set_name)
    for _, _, files in os.walk(root):
        if any(f.endswith(".csv") for f in files):
            return True
    return False


def load_manifest(set_name):
    path = os.path.join(pointset_dir(set_name), "manifest.json")
    if not os.path.exists(path):
        raise SystemExit(f"no point set for '{set_name}': run  generate --set {set_name}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_points(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [dict(point_id=r["point_id"], x=int(r["x"]), y=int(r["y"]))
                for r in csv.DictReader(f)]


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------

def strata_of(mask):
    """Stratum index (into STRATA) of every pixel of a 3-class mask."""
    leaf = mask > 0
    k = 2 * NEAR_PX + 1
    near = cv2.dilate(leaf.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    s = np.full(mask.shape, STRATA.index("far_bg"), np.uint8)
    s[near & ~leaf] = STRATA.index("near_bg")
    s[mask == MASK_GREEN] = STRATA.index("green")
    s[mask == MASK_YELLOW] = STRATA.index("yellow")
    s[mask == MASK_BROWN] = STRATA.index("brown")
    return s


def allocate(target, capacity):
    """Points per stratum: the target, capped by the nodes available; a shortfall
    is handed out one point at a time in REALLOCATION_ORDER."""
    n = {h: min(target[h], capacity[h]) for h in STRATA}
    left = sum(target.values()) - sum(n.values())
    while left > 0:
        moved = False
        for h in REALLOCATION_ORDER:
            if left and n[h] < capacity[h]:
                n[h] += 1
                left -= 1
                moved = True
        if not moved:
            break
    return n


def sample_points(mask, stem, allocation):
    rng = np.random.default_rng(SEED + zlib.crc32(stem.encode()))
    H, W = mask.shape
    ox, oy = (int(v) for v in rng.integers(0, GRID_STEP, size=2))
    ys, xs = np.meshgrid(np.arange(oy, H, GRID_STEP), np.arange(ox, W, GRID_STEP), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    s_px = strata_of(mask)
    s_node = s_px[ys, xs]
    pix_count = np.bincount(s_px.ravel(), minlength=len(STRATA))
    capacity = {h: int((s_node == i).sum()) for i, h in enumerate(STRATA)}
    n = allocate(allocation, capacity)
    rows = []
    for i, h in enumerate(STRATA):
        if n[h] == 0:
            continue
        idx = np.flatnonzero(s_node == i)
        pick = np.sort(rng.choice(idx, size=n[h], replace=False))
        for j in pick:
            rows.append(dict(x=int(xs[j]), y=int(ys[j]), stratum=h,
                             N_h_pixels=int(pix_count[i]), N_h_nodes=capacity[h], n_h=n[h],
                             weight=float(pix_count[i]) / n[h]))
    order = rng.permutation(len(rows))
    rows = [rows[k] for k in order]
    for k, r in enumerate(rows, 1):
        r["point_id"] = f"p{k:03d}"
    return rows, dict(grid_offset=[ox, oy], capacity=capacity, allocated=n,
                      pixels=dict(zip(STRATA, map(int, pix_count))))


def cmd_generate(args):
    ensure_defaults()
    set_name = args.set
    if annotations_exist(set_name):
        raise SystemExit(f"refused: annotations already exist for '{set_name}'; changing its "
                         f"points would invalidate them")
    pdir, ddir = pointset_dir(set_name), design_dir(set_name)
    if os.path.exists(os.path.join(pdir, "manifest.json")) and not args.force:
        raise SystemExit(f"a point set for '{set_name}' exists; nobody has labelled it yet, "
                         f"so --force regenerates it")
    items = read_image_list(set_name)
    if set_name == "calibration" and any(p not in ("plant_01", "plant_02", "plant_03", "plant_04")
                                         for p, _ in items):
        raise SystemExit("calibration photos must come from boxes 1-4 (plant_01-04)")
    if set_name == "heldout":
        if any(p not in ("plant_05", "plant_06", "plant_07", "plant_08") for p, _ in items):
            raise SystemExit("held-out photographs must come from trays 5-8")
        cal = {tuple(i) for i in read_image_list("calibration")}
        if cal & set(items):
            raise SystemExit("a held-out photo is also in the calibration list")
    for d in (pdir, ddir):
        if os.path.isdir(d):
            for f in os.listdir(d):
                os.remove(os.path.join(d, f))
        os.makedirs(d, exist_ok=True)
    allocation = SETS[set_name]["allocation"]
    images = []
    for plant, visit in items:
        photo = find_photo(plant, visit)
        stem = os.path.splitext(os.path.basename(photo))[0]
        mpath = reference_mask_path(set_name, plant, stem)
        if not os.path.exists(mpath):
            raise SystemExit(f"missing reference mask: {mpath}")
        mask = read_mask(mpath)
        if read_rgb(photo).shape[:2] != mask.shape:
            raise SystemExit(f"mask and photo sizes differ: {mpath}")
        rows, info = sample_points(mask, stem, allocation)
        blind = "point_id,x,y\n" + "".join(f"{r['point_id']},{r['x']},{r['y']}\n" for r in rows)
        ppath = os.path.join(pdir, stem + ".csv")
        write_atomic(ppath, blind)
        design = "point_id,x,y,stratum,N_h_pixels,N_h_nodes,n_h,weight\n" + "".join(
            f"{r['point_id']},{r['x']},{r['y']},{r['stratum']},{r['N_h_pixels']},"
            f"{r['N_h_nodes']},{r['n_h']},{r['weight']:.3f}\n" for r in rows)
        write_atomic(os.path.join(ddir, stem + ".design.csv"), design)
        images.append(dict(stem=stem, plant=plant, visit=visit,
                           photo=os.path.relpath(photo, HERE).replace("\\", "/"),
                           photo_sha256=sha256_file(photo),
                           reference_mask=os.path.relpath(mpath, HERE).replace("\\", "/"),
                           pointset_sha256=sha256_file(ppath), n_points=len(rows), **info))
        print(f"  {plant} {visit} {stem}: {len(rows)} points  "
              + " ".join(f"{h}={info['allocated'][h]}" for h in STRATA))
    manifest = dict(set=set_name, tool_version=TOOL_VERSION, created_utc=utc_now(),
                    seed=SEED, seed_rule="SEED + CRC32(photo stem)", grid_step_px=GRID_STEP,
                    near_band_px=NEAR_PX, reference=SETS[set_name]["reference"],
                    allocation=allocation, strata=list(STRATA), images=images)
    write_atomic(os.path.join(pdir, "manifest.json"), json.dumps(manifest, indent=2) + "\n")
    print(f"[OK] {len(images)} images -> {os.path.relpath(pdir, HERE)}")


# ---------------------------------------------------------------------------
# annotation files (shared by the window, status and comment)
# ---------------------------------------------------------------------------

class ImageRecord:
    """Labels and timing of one annotator on one image; saved as <stem>.csv + .json."""

    def __init__(self, folder, image, set_name, session, annotator):
        self.folder, self.image = folder, image
        self.stem = image["stem"]
        self.csv_path = os.path.join(folder, self.stem + ".csv")
        self.json_path = os.path.join(folder, self.stem + ".json")
        self.points = read_points(os.path.join(pointset_dir(set_name), self.stem + ".csv"))
        rng = np.random.default_rng(zlib.crc32(f"{annotator}|{session}|{self.stem}".encode()))
        self.order = [self.points[k]["point_id"] for k in rng.permutation(len(self.points))]
        self.by_id = {p["point_id"]: p for p in self.points}
        self.state = {pid: dict(label="", dwell_s=0.0, visits=0, changes=0,
                                first_label_utc="", last_label_utc="", view_half="")
                      for pid in self.by_id}
        self.meta = dict(tool_version=TOOL_VERSION, set=set_name, session=session,
                         annotator=annotator, image=self.stem, photo=image["photo"],
                         pointset_sha256=image["pointset_sha256"], n_points=len(self.points),
                         status="draft", sittings=[], active_seconds=0.0, comment="",
                         post_submit_comments=[], screen={}, submitted_utc="")
        if os.path.exists(self.json_path):
            with open(self.json_path, encoding="utf-8") as f:
                self.meta.update(json.load(f))
            if self.meta["pointset_sha256"] != image["pointset_sha256"]:
                raise SystemExit(f"{self.json_path}: labelled on a different point set")
            with open(self.csv_path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    st = self.state[r["point_id"]]
                    st.update(label=r["label"], dwell_s=float(r["dwell_s"] or 0),
                              visits=int(r["visits"] or 0), changes=int(r["changes"] or 0),
                              first_label_utc=r["first_label_utc"],
                              last_label_utc=r["last_label_utc"], view_half=r["view_half"])

    @property
    def submitted(self):
        return self.meta["status"] == "submitted"

    def n_labelled(self):
        return sum(1 for s in self.state.values() if s["label"])

    def save(self):
        if self.submitted and os.path.exists(self.csv_path) \
                and not os.access(self.csv_path, os.W_OK):
            raise RuntimeError("image already submitted")
        self.meta["active_seconds"] = round(sum(s["dwell_s"] for s in self.state.values()), 3)
        lines = [",".join(POINT_COLUMNS)]
        for k, pid in enumerate(self.order):
            p, s = self.by_id[pid], self.state[pid]
            lines.append(",".join(str(v) for v in (
                pid, p["x"], p["y"], s["label"], k, f"{s['dwell_s']:.3f}", s["visits"],
                s["changes"], s["first_label_utc"], s["last_label_utc"], s["view_half"])))
        write_atomic(self.csv_path, "\n".join(lines) + "\n")
        write_atomic(self.json_path, json.dumps(self.meta, indent=2) + "\n")

    def lock(self):
        make_read_only(self.csv_path)
        make_read_only(self.json_path)


# ---------------------------------------------------------------------------
# status, comment, calibrate
# ---------------------------------------------------------------------------

def cmd_status(args):
    root = os.path.join(GRID_ROOT, "annotations")
    if not os.path.isdir(root):
        print("no annotations yet")
        return
    print(f"{'set':<12}{'session':<9}{'annotator':<12}{'image':<28}{'points':>9}"
          f"{'status':>11}{'active min':>12}")
    for set_name in sorted(os.listdir(root)):
        try:
            n_images = len(load_manifest(set_name)["images"])
        except SystemExit:
            n_images = 0
        for session in sorted(os.listdir(os.path.join(root, set_name))):
            for annotator in sorted(os.listdir(os.path.join(root, set_name, session))):
                folder = os.path.join(root, set_name, session, annotator)
                done = 0
                for f in sorted(os.listdir(folder)):
                    if not f.endswith(".json"):
                        continue
                    with open(os.path.join(folder, f), encoding="utf-8") as fh:
                        meta = json.load(fh)
                    with open(os.path.join(folder, f[:-5] + ".csv"), encoding="utf-8") as fh:
                        n = sum(1 for r in csv.DictReader(fh) if r["label"])
                    done += meta["status"] == "submitted"
                    print(f"{set_name:<12}{session:<9}{annotator:<12}{meta['image']:<28}"
                          f"{n:>4}/{meta['n_points']:<4}{meta['status']:>11}"
                          f"{meta['active_seconds'] / 60:>12.1f}")
                print(f"{'':<33}-> {done}/{n_images} images submitted")


def cmd_comment(args):
    check_name("annotator", args.annotator)
    check_name("session", args.session)
    path = os.path.join(annotation_dir(args.set, args.session, args.annotator), args.image + ".json")
    if not os.path.exists(path):
        raise SystemExit(f"no annotation: {path}")
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    meta["post_submit_comments"].append(dict(utc=utc_now(), text=args.text))
    locked = not os.access(path, os.W_OK)
    make_writable(path)
    write_atomic(path, json.dumps(meta, indent=2) + "\n")
    if locked:
        make_read_only(path)
    print(f"[OK] comment added to {os.path.relpath(path, HERE)} (labels unchanged)")


def cmd_calibrate(args):
    check_name("annotator", args.annotator)
    check_name("session", args.session)
    manifest = load_manifest("calibration")
    folder = annotation_dir("calibration", args.session, args.annotator)
    expected = list(MASK_TO_LABEL.values())
    confusion = {(e, a): 0 for e in expected for a in LABELS}
    used = 0
    for image in manifest["images"]:
        jpath = os.path.join(folder, image["stem"] + ".json")
        if not os.path.exists(jpath):
            continue
        with open(jpath, encoding="utf-8") as f:
            if json.load(f)["status"] != "submitted":
                continue
        used += 1
        mask = read_mask(os.path.join(HERE, image["reference_mask"]))
        with open(os.path.join(folder, image["stem"] + ".csv"), encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ref = MASK_TO_LABEL[int(mask[int(r["y"]), int(r["x"])])]
                confusion[(ref, r["label"])] += 1
    if not used:
        raise SystemExit("no submitted calibration images for this annotator")
    print(f"Calibration of {args.annotator} ({used} images) against the corrected masks of "
          f"{CORRECTED_ANNOTATOR}. Rows: mask; columns: your answer.")
    print(f"{'mask':<12}" + "".join(f"{LABEL_TEXT[a]:>11}" for a in LABELS))
    for e in expected:
        print(f"{LABEL_TEXT[e]:<12}" + "".join(f"{confusion[(e, a)]:>11}" for a in LABELS))
    decided = sum(v for (e, a), v in confusion.items() if a != "uncertain")
    agree = sum(confusion[(e, e)] for e in expected)
    unsure = sum(confusion[(e, "uncertain")] for e in expected)
    total = decided + unsure
    print(f"agreement on decided points: {agree}/{decided} = {100 * agree / max(decided, 1):.1f} %; "
          f"uncertain: {unsure}/{total} = {100 * unsure / max(total, 1):.1f} %")
    out = os.path.join(GRID_ROOT, "calibration", f"{args.annotator}_{args.session}.csv")
    write_atomic(out, "mask_class,answer,count\n" + "".join(
        f"{e},{a},{confusion[(e, a)]}\n" for e in expected for a in LABELS))
    print(f"[OK] {os.path.relpath(out, HERE)}")


# ---------------------------------------------------------------------------
# example-patch atlas
# ---------------------------------------------------------------------------
# Candidates come from the corrected masks of boxes 1-4, never from a held-out
# or calibration photo. 'atlas --candidates' samples them by colour group
# (deterministic); the curated choice, with the answer under the written rule,
# is grid_points/atlas_selection.csv; 'atlas' renders the sheets from it.

ATLAS_SEED = 1
ATLAS_GROUPS = ("dull_light", "dull_dark", "vivid_chloro", "typical_brown", "yellow_green",
                "dark_green", "glare", "near_bg")
ATLAS_EXTRA_GROUPS = ("lit_green", "pale_green", "beige_not_leaf")   # second generator
ATLAS_PER_PHOTO = 3
ATLAS_PER_GROUP = 18
ATLAS_CASES = (
    ("healthy", "Healthy: every shade of green, also in shadow, and the paler main veins"),
    ("chlorotic", "Chlorotic: clearly yellower than the healthy green of the same leaf, tissue alive"),
    ("necrotic_typical", "Necrotic: brown dead tissue"),
    ("necrotic_pale", "Necrotic, pale: cream, beige, straw or bleached white dry tissue"),
    ("necrotic_dull_dark", "Necrotic, dull dark: olive-khaki or dark brown, no fresh green left"),
    ("not_leaf", "Not leaf: tarp, pot, soil, stem, hole in the leaf"),
    ("uncertain", "Uncertain: glare, too dark to read, or a blurred mix of two classes"),
    ("contrast", "Look-alikes: the same question, two different answers"),
)


def atlas_photos():
    """(stem, plant, photo, corrected mask) of boxes 1-4 minus the calibration photos."""
    cal = set()
    try:
        cal = {i["stem"] for i in load_manifest("calibration")["images"]}
    except SystemExit:
        pass
    out = []
    root = CORRECTED_MASK_ROOT
    for plant in sorted(os.listdir(root)):
        folder = os.path.join(root, plant, "dataset", "annotators", CORRECTED_ANNOTATOR, "masks")
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            stem = f[:-len("_mask.tif")]
            if not f.endswith("_mask.tif") or stem in cal:
                continue
            photo = next((os.path.join(PHOTO_ROOT, plant, v, stem + ".JPG")
                          for v in sorted(os.listdir(os.path.join(PHOTO_ROOT, plant)))
                          if os.path.exists(os.path.join(PHOTO_ROOT, plant, v, stem + ".JPG"))), None)
            if photo:
                out.append((stem, plant, photo, os.path.join(folder, f)))
    return out


def _patch_colour(img):
    """OpenCV 8-bit Lab of a 5x5 mean: L (0-255), chroma, hue (deg)."""
    lab = cv2.cvtColor(cv2.blur(img, (5, 5)), cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    return L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def atlas_candidates():
    """{group: [(stem, plant, x, y, L*, C, h)]} - deterministic (ATLAS_SEED)."""
    rng, rng2 = np.random.default_rng(ATLAS_SEED), np.random.default_rng(ATLAS_SEED + 1)
    groups = {k: [] for k in ATLAS_GROUPS + ATLAS_EXTRA_GROUPS}
    images = {}
    for stem, plant, photo, mpath in atlas_photos():
        img, m = read_rgb(photo), read_mask(mpath)
        images[stem] = img
        L, C, h = _patch_colour(img)
        leaf = m > 0
        Y, B, Gr = m == MASK_YELLOW, m == MASK_BROWN, m == MASK_GREEN
        near = (cv2.dilate(leaf.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0) & ~leaf
        sel = {"dull_light": (Y | B) & (L >= 140) & (C < 40) & (h > 40) & (h < 115),
               "dull_dark": (Y | B) & (L >= 20) & (L < 90) & (C < 40),
               "vivid_chloro": Y & (C >= 40) & (L >= 100),
               "typical_brown": B & (L >= 90) & (L < 140) & (h < 80) & (C >= 12),
               "yellow_green": (Gr | Y) & (h >= 100) & (h < 112) & (C >= 35),
               "dark_green": Gr & (L < 70) & (h > 115),
               "glare": leaf & (L >= 200) & (C < 15),
               "near_bg": near}
        extra = {"lit_green": Gr & (L >= 100) & (L < 150) & (h > 120) & (h < 140) & (C >= 30),
                 "pale_green": Gr & (L >= 150) & (h >= 112) & (h < 125),
                 "beige_not_leaf": near & (L >= 60) & (L < 170) & (C < 25) & (h > 40) & (h < 110)}
        for generator, table in ((rng, sel), (rng2, extra)):
            for k, s in table.items():
                ys, xs = np.nonzero(s)
                if len(ys):
                    pick = generator.choice(len(ys), min(ATLAS_PER_PHOTO, len(ys)), replace=False)
                    groups[k] += [(stem, plant, int(xs[i]), int(ys[i]), float(L[ys[i], xs[i]] / 2.55),
                                   float(C[ys[i], xs[i]]), float(h[ys[i], xs[i]])) for i in pick]
    for generator, names in ((rng, ATLAS_GROUPS), (rng2, ATLAS_EXTRA_GROUPS)):
        for k in names:
            generator.shuffle(groups[k])
            groups[k] = groups[k][:ATLAS_PER_GROUP]
    return groups, images


def _crop(img, x, y, half):
    H, W = img.shape[:2]
    c = np.zeros((2 * half + 1, 2 * half + 1, 3), np.uint8)
    x0, y0 = x - half, y - half
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x + half + 1, W), min(y + half + 1, H)
    c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return c


def _marked_tile(img, x, y, half=24, scale=4):
    """Zoomed crop with the same marker as the labelling window."""
    t = cv2.resize(_crop(img, x, y, half), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    p, g = half * scale, max(3, scale // 2)
    for colour, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.rectangle(t, (p - g, p - g), (p + scale + g - 1, p + scale + g - 1), colour, w)
    return t


def _caption(tile, text, height=22, size=0.45):
    t = cv2.copyMakeBorder(tile, 0, height, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, text, (4, t.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def _grid(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def write_jpg(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise SystemExit(f"cannot encode {path}")
    buf.tofile(path)


def cmd_atlas(args):
    ensure_defaults()
    out = os.path.join(GRID_ROOT, "atlas")
    groups, images = atlas_candidates()
    if args.candidates:
        rows = ["candidate_id,group,stem,plant,x,y,L_star,chroma,hue"]
        for k, items in groups.items():
            tiles = []
            for i, (stem, plant, x, y, Ls, C, h) in enumerate(items):
                rows.append(f"{k}-{i:02d},{k},{stem},{plant},{x},{y},{Ls:.1f},{C:.1f},{h:.1f}")
                tiles.append(_caption(_marked_tile(images[stem], x, y),
                                      f"{i:02d} {plant[-2:]} L{Ls:.0f} C{C:.0f} h{h:.0f}"))
            write_jpg(os.path.join(out, "candidates", f"{k}.jpg"), _grid(tiles, 6))
        write_atomic(os.path.join(out, "candidates", "candidates.csv"), "\n".join(rows) + "\n")
        print(f"[OK] {sum(map(len, groups.values()))} candidates -> "
              f"{os.path.relpath(os.path.join(out, 'candidates'), HERE)}")
        return
    sel_path = os.path.join(GRID_ROOT, "atlas_selection.csv")
    with open(sel_path, encoding="utf-8", newline="") as f:
        sel = list(csv.DictReader(f))
    cand = {f"{k}-{i:02d}": c for k, items in groups.items() for i, c in enumerate(items)}
    known = {c for c, _ in ATLAS_CASES}
    for r in sel:
        if r["candidate_id"] not in cand:
            raise SystemExit(f"{sel_path}: unknown candidate {r['candidate_id']}")
        if r["case"] not in known or r["answer"] not in LABELS:
            raise SystemExit(f"{sel_path}: bad case or answer in {r}")
    n = 0
    for case, title in ATLAS_CASES:
        rows = [r for r in sel if r["case"] == case]
        if not rows:
            continue
        tiles = []
        for r in rows:
            stem, plant, x, y = cand[r["candidate_id"]][:4]
            img = images[stem]
            close = _marked_tile(img, x, y, half=24, scale=5)                     # 245 px
            wide = cv2.resize(_crop(img, x, y, 120), (close.shape[1], close.shape[0]),
                              interpolation=cv2.INTER_AREA)
            s = close.shape[0] / 241.0
            p0, p1 = int(round((120 - 24) * s)), int(round((120 + 25) * s))
            for colour, w in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.rectangle(wide, (p0, p0), (p1, p1), colour, w)
            pair = np.hstack([close, np.full((close.shape[0], 6, 3), 255, np.uint8), wide])
            pair = _caption(pair, f"{LABEL_TEXT[r['answer']].upper()}  -  {r['note']}", height=26, size=0.5)
            tiles.append(cv2.copyMakeBorder(pair, 4, 8, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        write_jpg(os.path.join(out, f"atlas_{case}.jpg"), _grid(tiles, 2))
        n += len(rows)
    print(f"[OK] {n} example patches in {len({r['case'] for r in sel})} sheets -> "
          f"{os.path.relpath(out, HERE)}")


# ---------------------------------------------------------------------------
# labelling window
# ---------------------------------------------------------------------------

if QtWidgets is not None:
    Qt = QtCore.Qt

    def to_qimage(rgb):
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()

    class CropView(QtWidgets.QWidget):
        """Zoomed crop around the point, nearest-neighbour, with a marker that
        leaves the target pixel itself unobstructed."""

        def __init__(self):
            super().__init__()
            self.setMinimumSize(420, 420)
            self.img = None
            self.x = self.y = 0
            self.half = VIEW_HALF_DEFAULT
            self.show_marker = True
            self.paused = False

        def set_point(self, img, x, y):
            self.img, self.x, self.y = img, x, y
            self.update()

        def paintEvent(self, _):
            p = QtGui.QPainter(self)
            p.fillRect(self.rect(), QtGui.QColor(VIEW_BACKGROUND))
            if self.img is None or self.paused:
                p.setPen(QtGui.QColor("white"))
                p.drawText(self.rect(), Qt.AlignCenter, "Paused - press P" if self.paused else "")
                return
            h = self.half
            H, W = self.img.shape[:2]
            crop = np.zeros((2 * h + 1, 2 * h + 1, 3), np.uint8)
            x0, y0, x1, y1 = self.x - h, self.y - h, self.x + h + 1, self.y + h + 1
            sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.img[sy0:sy1, sx0:sx1]
            side = 2 * h + 1
            scale = max(1, min(self.width(), self.height()) // side)
            size = side * scale
            left, top = (self.width() - size) // 2, (self.height() - size) // 2
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, False)
            p.drawImage(QtCore.QRect(left, top, size, size), to_qimage(crop))
            if not self.show_marker:
                return
            cx0, cy0 = left + h * scale, top + h * scale        # target pixel block
            gap = max(3, scale // 2)
            box = QtCore.QRect(cx0 - gap, cy0 - gap, scale + 2 * gap, scale + 2 * gap)
            arm = max(12, 3 * scale)
            mid_x, mid_y = cx0 + scale // 2, cy0 + scale // 2
            ticks = [(mid_x, box.top() - 4, mid_x, box.top() - 4 - arm),
                     (mid_x, box.bottom() + 4, mid_x, box.bottom() + 4 + arm),
                     (box.left() - 4, mid_y, box.left() - 4 - arm, mid_y),
                     (box.right() + 4, mid_y, box.right() + 4 + arm, mid_y)]
            for colour, width in (("black", 3), ("white", 1)):
                p.setPen(QtGui.QPen(QtGui.QColor(colour), width))
                p.drawRect(box)
                for t in ticks:
                    p.drawLine(*t)

    class ContextView(QtWidgets.QWidget):
        """Whole photo, small, with the crop window marked (no mask, no classes)."""

        def __init__(self):
            super().__init__()
            self.setFixedSize(380, 290)
            self.thumb = None
            self.factor = 1.0
            self.box = None
            self.paused = False

        def set_image(self, img):
            self.factor = min(self.width() / img.shape[1], self.height() / img.shape[0])
            small = cv2.resize(img, (int(img.shape[1] * self.factor), int(img.shape[0] * self.factor)),
                               interpolation=cv2.INTER_AREA)
            self.thumb = to_qimage(small)
            self.update()

        def set_box(self, x, y, half):
            self.box = (x, y, half)
            self.update()

        def paintEvent(self, _):
            p = QtGui.QPainter(self)
            p.fillRect(self.rect(), QtGui.QColor(VIEW_BACKGROUND))
            if self.thumb is None or self.paused:
                return
            ox = (self.width() - self.thumb.width()) // 2
            oy = (self.height() - self.thumb.height()) // 2
            p.drawImage(ox, oy, self.thumb)
            if self.box:
                x, y, h = self.box
                f = self.factor
                r = QtCore.QRectF(ox + (x - h) * f, oy + (y - h) * f,
                                  max(6.0, (2 * h + 1) * f), max(6.0, (2 * h + 1) * f))
                for colour, width in (("black", 3), ("white", 1)):
                    p.setPen(QtGui.QPen(QtGui.QColor(colour), width))
                    p.drawRect(r)

    class LabelWindow(QtWidgets.QMainWindow):

        def __init__(self, set_name, session, annotator, manifest):
            super().__init__()
            self.set_name, self.session, self.annotator = set_name, session, annotator
            self.folder = annotation_dir(set_name, session, annotator)
            os.makedirs(self.folder, exist_ok=True)
            rng = np.random.default_rng(zlib.crc32(f"{annotator}|{session}".encode()))
            images = manifest["images"]
            self.images = [images[k] for k in rng.permutation(len(images))]
            self.rec = None
            self.img = None
            self.idx = 0
            self.paused = False
            self.clock = QtCore.QElapsedTimer()
            self.last_input = QtCore.QElapsedTimer()
            self.last_input.start()
            self.sitting_start = None
            self._build()
            QtWidgets.QApplication.instance().installEventFilter(self)
            self.idle_timer = QtCore.QTimer(self)
            self.idle_timer.timeout.connect(self._check_idle)
            self.idle_timer.start(1000)
            if not self.open_next_image():
                QtCore.QTimer.singleShot(0, self._all_done)

        # ---- layout -------------------------------------------------------
        def _build(self):
            self.setWindowTitle(f"Grid-point labeller - {self.annotator} - {self.set_name}"
                                f" ({self.session})")
            self.crop = CropView()
            self.context = ContextView()
            self.info = QtWidgets.QLabel()
            self.info.setWordWrap(True)
            self.answer = QtWidgets.QLabel()
            font = self.answer.font()
            font.setPointSize(font.pointSize() + 3)
            font.setBold(True)
            self.answer.setFont(font)
            side = QtWidgets.QVBoxLayout()
            side.addWidget(self.context)
            side.addWidget(self.info)
            side.addWidget(self.answer)
            self.buttons = {}
            for lab in LABELS:
                b = QtWidgets.QPushButton(f"{LABEL_TEXT[lab]}   ({' / '.join(LABEL_KEYS[lab])})")
                b.setCheckable(True)
                b.setFocusPolicy(Qt.NoFocus)
                b.clicked.connect(lambda _=False, lab=lab: self.set_label(lab))
                side.addWidget(b)
                self.buttons[lab] = b
            nav = QtWidgets.QHBoxLayout()
            for text, slot in (("< Previous", lambda: self.step(-1)), ("Next >", lambda: self.step(1))):
                b = QtWidgets.QPushButton(text)
                b.setFocusPolicy(Qt.NoFocus)
                b.clicked.connect(slot)
                nav.addWidget(b)
            side.addLayout(nav)
            tools = QtWidgets.QHBoxLayout()
            for text, slot in (("Zoom -", lambda: self.zoom(1)), ("Zoom +", lambda: self.zoom(-1)),
                               ("Marker", self.toggle_marker), ("Pause", self.toggle_pause),
                               ("Criteria", self.show_criteria)):
                b = QtWidgets.QPushButton(text)
                b.setFocusPolicy(Qt.NoFocus)
                b.clicked.connect(slot)
                tools.addWidget(b)
            side.addLayout(tools)
            side.addWidget(QtWidgets.QLabel("Comment on this image (optional):"))
            self.comment = QtWidgets.QPlainTextEdit()
            self.comment.setMaximumHeight(70)
            self.comment.textChanged.connect(self._comment_changed)
            side.addWidget(self.comment)
            self.submit_btn = QtWidgets.QPushButton("Submit image (Ctrl+Enter)")
            self.submit_btn.setFocusPolicy(Qt.NoFocus)
            self.submit_btn.clicked.connect(self.submit)
            side.addWidget(self.submit_btn)
            help_text = QtWidgets.QLabel(
                "Label the pixel inside the small square.\n"
                "G/1 healthy  Y/2 chlorotic  D/3 necrotic  U/4 uncertain  X/5 not leaf\n"
                "Left/Backspace previous  Right next  +/- zoom  Space marker  P pause  F1 criteria\n"
                "Esc leaves the comment box.")
            help_text.setStyleSheet("color: #555;")
            side.addWidget(help_text)
            side.addStretch(1)
            panel = QtWidgets.QWidget()
            panel.setLayout(side)
            panel.setFixedWidth(400)
            central = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(central)
            row.addWidget(self.crop, 1)
            row.addWidget(panel)
            self.setCentralWidget(central)
            central.setFocusPolicy(Qt.StrongFocus)
            central.setFocus()
            self.resize(1280, 820)

        # ---- images -------------------------------------------------------
        def open_next_image(self):
            for image in self.images:
                rec = ImageRecord(self.folder, image, self.set_name, self.session, self.annotator)
                if not rec.submitted:
                    self.open_image(rec)
                    return True
            return False

        def open_image(self, rec):
            self.rec = rec
            self.img = read_rgb(os.path.join(HERE, rec.image["photo"]))
            if sha256_file(os.path.join(HERE, rec.image["photo"])) != rec.image["photo_sha256"]:
                raise SystemExit(f"photo changed since the point set was made: {rec.image['photo']}")
            self.context.set_image(self.img)
            screen = self.screen()
            rec.meta["screen"] = dict(name=screen.name(), width=screen.size().width(),
                                      height=screen.size().height(),
                                      device_pixel_ratio=screen.devicePixelRatio())
            self.sitting_start = utc_now()
            rec.meta["sittings"].append([self.sitting_start, ""])
            self.comment.blockSignals(True)
            self.comment.setPlainText(rec.meta.get("comment", ""))
            self.comment.blockSignals(False)
            unlabelled = [k for k, pid in enumerate(rec.order) if not rec.state[pid]["label"]]
            self.idx = unlabelled[0] if unlabelled else 0
            self.show_point()
            rec.save()

        def _close_sitting(self):
            if self.rec is not None and not self.rec.submitted and self.rec.meta["sittings"]:
                self._flush_dwell()
                self.rec.meta["sittings"][-1][1] = utc_now()
                self.rec.save()

        # ---- points -------------------------------------------------------
        @property
        def pid(self):
            return self.rec.order[self.idx]

        def show_point(self):
            pt = self.rec.by_id[self.pid]
            st = self.rec.state[self.pid]
            st["visits"] += 1
            self.crop.set_point(self.img, pt["x"], pt["y"])
            self.context.set_box(pt["x"], pt["y"], self.crop.half)
            for lab, b in self.buttons.items():
                b.setChecked(st["label"] == lab)
            self.answer.setText(f"Answer: {LABEL_TEXT[st['label']]}" if st["label"] else "Answer: -")
            n_img = len(self.images)
            k_img = [i["stem"] for i in self.images].index(self.rec.stem) + 1
            self.info.setText(f"Image {k_img} of {n_img}   ({self.rec.stem})\n"
                              f"Point {self.idx + 1} of {len(self.rec.order)}   "
                              f"labelled {self.rec.n_labelled()}")
            self.clock.restart()

        def _flush_dwell(self):
            if self.rec is not None and not self.paused and self.clock.isValid():
                self.rec.state[self.pid]["dwell_s"] += self.clock.restart() / 1000.0

        def set_label(self, lab):
            if self.paused or self.rec is None or self.rec.submitted:
                return
            self._flush_dwell()
            st = self.rec.state[self.pid]
            now = utc_now()
            if st["label"] and st["label"] != lab:
                st["changes"] += 1
            if not st["first_label_utc"]:
                st["first_label_utc"] = now
            st["label"], st["last_label_utc"], st["view_half"] = lab, now, self.crop.half
            self.rec.save()
            n = len(self.rec.order)
            nxt = next((k % n for k in range(self.idx + 1, self.idx + n + 1)
                        if not self.rec.state[self.rec.order[k % n]]["label"]), None)
            if nxt is None:
                self.show_point()
                self.answer.setText(f"Answer: {LABEL_TEXT[lab]}   - all points labelled: "
                                    f"review or submit")
            else:
                self.idx = nxt
                self.show_point()

        def step(self, d):
            if self.paused or self.rec is None:
                return
            self._flush_dwell()
            self.idx = (self.idx + d) % len(self.rec.order)
            self.show_point()

        def zoom(self, d):
            k = VIEW_HALVES.index(self.crop.half) if self.crop.half in VIEW_HALVES else 2
            self.crop.half = VIEW_HALVES[min(max(k + d, 0), len(VIEW_HALVES) - 1)]
            self.crop.update()
            pt = self.rec.by_id[self.pid]
            self.context.set_box(pt["x"], pt["y"], self.crop.half)

        def toggle_marker(self):
            self.crop.show_marker = not self.crop.show_marker
            self.crop.update()

        def set_paused(self, paused):
            if paused == self.paused:
                return
            if paused:
                self._flush_dwell()
            self.paused = paused
            self.crop.paused = self.context.paused = paused
            self.crop.update()
            self.context.update()
            if not paused:
                self.clock.restart()

        def toggle_pause(self):
            self.set_paused(not self.paused)

        def show_criteria(self):
            path = os.path.join(GRID_ROOT, "criteria.md")
            text = open(path, encoding="utf-8").read() if os.path.exists(path) else DEFAULT_CRITERIA
            was = self.paused
            self.set_paused(True)
            dlg = QtWidgets.QDialog(self)
            dlg.setWindowTitle("Class criteria")
            lay = QtWidgets.QVBoxLayout(dlg)
            view = QtWidgets.QTextBrowser()
            view.setSearchPaths([GRID_ROOT])      # the atlas images of criteria.md
            view.setMarkdown(text)
            lay.addWidget(view)
            ok = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
            ok.accepted.connect(dlg.accept)
            lay.addWidget(ok)
            dlg.resize(1080, 820)
            dlg.exec()
            self.set_paused(was)

        def _comment_changed(self):
            if self.rec is not None and not self.rec.submitted:
                self.rec.meta["comment"] = self.comment.toPlainText()
                self.rec.save()

        def submit(self):
            if self.rec is None or self.rec.submitted:
                return
            missing = len(self.rec.order) - self.rec.n_labelled()
            if missing:
                QtWidgets.QMessageBox.information(
                    self, "Not finished", f"{missing} points still have no answer.")
                return
            was = self.paused
            self.set_paused(True)
            ans = QtWidgets.QMessageBox.question(
                self, "Submit image",
                "Submit this image? Its labels are locked afterwards; later notes go through "
                "the 'comment' command.")
            if ans != QtWidgets.QMessageBox.Yes:
                self.set_paused(was)
                return
            self.rec.meta["sittings"][-1][1] = utc_now()
            self.rec.meta["status"] = "submitted"
            self.rec.meta["submitted_utc"] = utc_now()
            self.rec.save()
            self.rec.lock()
            self.set_paused(False)
            if not self.open_next_image():
                self._all_done()

        def _all_done(self):
            self.rec = None
            QtWidgets.QMessageBox.information(
                self, "Done", f"All images of '{self.set_name}' ({self.session}) are submitted. "
                              f"Thank you.")
            self.close()

        # ---- events -------------------------------------------------------
        def keyPressEvent(self, e):
            key, mods = e.key(), e.modifiers()
            if self.comment.hasFocus():
                if key == Qt.Key_Escape:
                    self.centralWidget().setFocus()
                return
            if key in (Qt.Key_Return, Qt.Key_Enter) and mods & Qt.ControlModifier:
                self.submit()
                return
            if key == Qt.Key_P:
                self.toggle_pause()
                return
            if key == Qt.Key_F1:
                self.show_criteria()
                return
            if self.paused:
                return
            text = e.text().upper()
            for lab, keys in LABEL_KEYS.items():
                if text and text in keys:
                    self.set_label(lab)
                    return
            if key in (Qt.Key_Left, Qt.Key_Backspace):
                self.step(-1)
            elif key == Qt.Key_Right:
                self.step(1)
            elif key in (Qt.Key_Plus, Qt.Key_Equal):
                self.zoom(-1)
            elif key == Qt.Key_Minus:
                self.zoom(1)
            elif key == Qt.Key_Space:
                self.toggle_marker()
            else:
                super().keyPressEvent(e)

        def eventFilter(self, obj, e):
            if e.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.MouseButtonPress, QtCore.QEvent.Wheel):
                self.last_input.restart()
            return False

        def _check_idle(self):
            """Automatic pause after IDLE_PAUSE_S without input; only the time up to the last input counts."""
            if self.paused or self.rec is None or self.rec.submitted or not self.clock.isValid():
                return
            idle_ms = self.last_input.elapsed()
            if idle_ms < IDLE_PAUSE_S * 1000:
                return
            credited = max(0, self.clock.elapsed() - idle_ms) / 1000.0
            self.rec.state[self.pid]["dwell_s"] += credited
            self.clock.restart()
            self.rec.meta["idle_pauses"] = self.rec.meta.get("idle_pauses", 0) + 1
            self.rec.save()
            self.set_paused(True)

        def changeEvent(self, e):
            if e.type() == QtCore.QEvent.ActivationChange and not self.isActiveWindow() \
                    and QtWidgets.QApplication.activeModalWidget() is None:
                self.set_paused(True)
            super().changeEvent(e)

        def closeEvent(self, e):
            self._close_sitting()
            super().closeEvent(e)


def cmd_annotate(args):
    if QtWidgets is None:
        raise SystemExit("PySide6 is needed for the labelling window (pip install PySide6)")
    check_name("annotator", args.annotator)
    check_name("session", args.session)
    ensure_defaults()
    manifest = load_manifest(args.set)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = LabelWindow(args.set, args.session, args.annotator, manifest)
    win.show()
    return app.exec()


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="build the point set of a set (deterministic)")
    g.add_argument("--set", choices=SETS, required=True)
    g.add_argument("--force", action="store_true", help="regenerate (only if nobody labelled)")
    a = sub.add_parser("annotate", help="open the labelling window")
    a.add_argument("--annotator", required=True)
    a.add_argument("--set", choices=SETS, required=True)
    a.add_argument("--session", default="main", help="main (default) or repeat")
    sub.add_parser("status", help="progress of every annotator")
    c = sub.add_parser("calibrate", help="calibration answers vs the corrected masks")
    c.add_argument("--annotator", required=True)
    c.add_argument("--session", default="main")
    m = sub.add_parser("comment", help="add a note to a submitted image")
    m.add_argument("--annotator", required=True)
    m.add_argument("--set", choices=SETS, required=True)
    m.add_argument("--session", default="main")
    m.add_argument("--image", required=True, help="photo stem, e.g. DJI_20260804114346_0006_D")
    m.add_argument("--text", required=True)
    t = sub.add_parser("atlas", help="example-patch atlas (boxes 1-4, not calibration photos)")
    t.add_argument("--candidates", action="store_true",
                   help="sample candidate patches by colour group for curation")
    args = ap.parse_args(argv)
    return {"generate": cmd_generate, "annotate": cmd_annotate, "status": cmd_status,
            "calibrate": cmd_calibrate, "comment": cmd_comment, "atlas": cmd_atlas}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
