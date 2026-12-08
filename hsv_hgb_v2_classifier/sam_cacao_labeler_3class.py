"""
SAM 2 + manual severity labeler for cacao seedlings - 3-CLASS VERSION.

3-class variant of the repository labeler (tools/sam_labeler/sam_cacao_labeler.py,
not modified) for correcting the masks written by autolabel_color_hsv_v2.py.
Three classes are painted on a single editable label layer:
    0 background
    1 green  (good leaf)                 G
    2 brown  (necrosis / dry leaf)       D
    3 yellow (chlorosis)                 Y
Every tool works on the class selected in the toolbar when painting; erasing
removes the labels of any class.

Where the masks live (difference with the original): the images are opened
from "plant_dataset/<plant>/<visit>/", but the masks are NOT read or written
next to the images. They are read and written in the 3-class mask tree
(default: masks_3class/ next to this file, option --masks):
    <masks>/<plant>/dataset/masks/            automatic masks
    <masks>/<plant>/dataset/annotators/NAME/  corrections with --annotator NAME
    <masks>/<plant>/metadata/                 progress
With --annotator, each image opens with your saved correction if it exists,
otherwise with the automatic 3-class mask (read only); saving writes only to
annotators/NAME/, so the automatic masks are never overwritten. Nothing is
written inside "plant_dataset" and "Delete image" is always disabled.

Tools:
    S / 1  SAM       -> positive/negative points and box (Ctrl+drag)
    B / 2  Brush     -> paint (left) / erase (right), wheel = size
    E / 3  Eraser    -> erase (left) / paint (right), wheel = size
    L / 4  Lasso     -> fill (left) / erase (right) a freehand contour
    W / 5  Wand      -> region of similar colour, wheel = tolerance
    P / 6  Polygon   -> click vertex by vertex to outline the canopy

All edits go through one layer with undo/redo and are written to disk on save.

Usage (from the hsv_hgb_v2_classifier folder):
    # review / extend the corrections used to train the colour classifier
    python sam_cacao_labeler_3class.py --annotator NAME
    # correct the automatic masks written by 'autolabel_color_hsv_v2.py label'
    python sam_cacao_labeler_3class.py --masks outputs/masks --annotator NAME

SAM 2.1 base checkpoint (optional; without it only the manual tools work),
first one found: SAM2_CHECKPOINT environment variable,
hsv_hgb_v2_classifier/models/sam2.1_hiera_base_plus.pt, <repo>/models/.
"""

import os
import sys
import argparse
import json
import re
import math
import cv2
import numpy as np

# torch, SAM 2 and rasterio are optional: without them the labeler still works
# in manual mode (JPG/PNG images and masks written with OpenCV)
try:
    import torch
except ImportError:
    torch = None

try:
    import rasterio
except ImportError:
    rasterio = None

# PySide6 Imports
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QFileDialog, QLabel,
    QMessageBox, QProgressBar, QComboBox, QSpinBox,
    QSlider, QCheckBox, QButtonGroup, QFrame
)
from PySide6.QtGui import (
    QPainter, QPixmap, QImage, QPen, QColor, QMouseEvent,
    QPolygonF, QShortcut, QKeySequence, QIcon
)
from PySide6.QtCore import Qt, Signal, QRectF, QPointF

# ==========================================
# 1. CONFIGURATION
# ==========================================
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_MASK_ROOT = os.path.join(HERE, "masks_3class")

# SAM 2.1 base checkpoint (not versioned): the SAM2_CHECKPOINT environment
# variable, then models/ next to this file, then <repo>/models/; the first path found wins.
_CHECKPOINT_CANDIDATES = [
    p for p in (
        os.environ.get("SAM2_CHECKPOINT", ""),
        os.path.join(HERE, "models", "sam2.1_hiera_base_plus.pt"),
        os.path.join(REPO_ROOT, "models", "sam2.1_hiera_base_plus.pt"),
    ) if p
]
CHECKPOINT = next((p for p in _CHECKPOINT_CANDIDATES if os.path.exists(p)), _CHECKPOINT_CANDIDATES[0])
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
DEVICE = "cuda"

SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.dng')

CLASS_BACKGROUND = 0
CLASS_GREEN = 1   # Good plant
CLASS_BROWN = 2   # Bad plant: necrosis / dry leaf
CLASS_YELLOW = 3  # Chlorosis
CLASS_MAX = CLASS_YELLOW
LABEL_CLASSES = (CLASS_GREEN, CLASS_BROWN, CLASS_YELLOW)

CLASS_NAMES = {CLASS_GREEN: "Green", CLASS_BROWN: "Brown", CLASS_YELLOW: "Yellow"}

COLOR_GREEN_RGB = (0, 255, 0)
COLOR_BROWN_RGB = (255, 140, 0)
COLOR_YELLOW_RGB = (255, 255, 0)
CLASS_RGB = {CLASS_GREEN: COLOR_GREEN_RGB, CLASS_BROWN: COLOR_BROWN_RGB, CLASS_YELLOW: COLOR_YELLOW_RGB}

# Background of the class selector (dark enough for the light text)
CLASS_COMBO_BG = {CLASS_GREEN: "#2d6a4f", CLASS_BROWN: "#8a4b08", CLASS_YELLOW: "#8a7a00"}

# RGBA colour of the temporary SAM proposal
COLOR_SAM_RGBA = (0, 255, 255, 120)

# Tools
MODE_SAM = "sam"
MODE_BRUSH = "brush"
MODE_ERASER = "eraser"
MODE_LASSO = "lasso"
MODE_WAND = "wand"
MODE_POLYGON = "polygon"

MODE_NAMES = {
    MODE_SAM: "SAM",
    MODE_BRUSH: "Brush",
    MODE_ERASER: "Eraser",
    MODE_LASSO: "Lasso",
    MODE_WAND: "Wand",
    MODE_POLYGON: "Polygon",
}

MODE_HELP = {
    MODE_SAM: (
        "SAM | Left click: positive | Right click: negative | "
        "Ctrl+drag left: box | A/Space: accept | Shift+A: subtract | "
        "M: another mask | Esc: clear SAM | "
        "Shift+left click: erase region | Shift+drag right: erase box"
    ),
    MODE_BRUSH: (
        "Brush | Left click: paint | Right click: erase | "
        "Wheel: size | Ctrl+wheel: zoom | "
        "Shift+click: straight line from the last stroke | +/-: size"
    ),
    MODE_ERASER: (
        "Eraser | Left click: erase | Right click: paint | "
        "Wheel: size | Ctrl+wheel: zoom | "
        "Shift+click: straight line from the last stroke | +/-: size"
    ),
    MODE_LASSO: (
        "Lasso | Drag left: fill contour | "
        "Drag right: erase contour | Wheel: zoom"
    ),
    MODE_WAND: (
        "Wand | Left click: add region of similar colour | "
        "Right click: remove region | Wheel: tolerance | Ctrl+wheel: zoom"
    ),
    MODE_POLYGON: (
        "Polygon | Click vertices around the canopy (left click starts a fill, "
        "right click starts an erase) | Click the first vertex, double click, "
        "A/Space or C: close | Ctrl+Z/Backspace: remove last vertex | "
        "Esc: cancel | Wheel: zoom"
    ),
}

COMMON_HELP = (
    "G/D/Y: class Green/Brown/Yellow | Middle button: pan | Ctrl+Z / Ctrl+Y: undo / redo | "
    "V: show mask | H: fill holes | N: remove noise | "
    "←/→: navigate | Enter: save | Shift+Enter: save and next | R / Ctrl+0: reset zoom"
)

BRUSH_MIN = 1
BRUSH_MAX = 300
BRUSH_DEFAULT = 12

WAND_MIN = 1
WAND_MAX = 100
WAND_DEFAULT = 12

CLEAN_AREA_DEFAULT = 50

ZOOM_MIN = 0.25
ZOOM_MAX = 40.0

MAX_UNDO = 20

# Screen distance (px) to the first vertex that closes a polygon
POLYGON_CLOSE_PX = 10

WINDOW_TITLE = "SAM 2 - Severity Labeler (Cacao) - 3 classes"

# Which SAM candidate is shown first (SAM returns a sub-part, a part and the whole)
GRANULARITY_PART = "part"
GRANULARITY_BEST = "best"
GRANULARITY_WHOLE = "whole"


# ==========================================
# 2. UTILITIES
# ==========================================

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def get_image_list(folder_path):
    if not os.path.isdir(folder_path):
        return []
    files = [f for f in os.listdir(folder_path)
             if f.lower().endswith(SUPPORTED_EXTENSIONS) and not f.startswith('.')]
    files.sort(key=natural_sort_key)
    return files


def get_mask_filename(image_filename):
    base, _ = os.path.splitext(image_filename)
    return f"{base}_mask.tif"


def get_overlay_filename(image_filename):
    return os.path.splitext(image_filename)[0] + "_overlay.jpg"


# ==========================================
# 3. SAM 2 MODEL
# ==========================================

class SAM2Predictor:

    def __init__(self):
        if torch is None:
            raise RuntimeError("torch is not installed.")

        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.predictor = None
        self.image_set = False
        self.load_model()

    def load_model(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        print(f"Loading SAM 2 on {self.device}...")
        model = build_sam2(MODEL_CONFIG, CHECKPOINT, device=self.device)
        self.predictor = SAM2ImagePredictor(model)
        print("SAM 2 loaded successfully.")

    def set_image(self, image: np.ndarray):
        if self.predictor:
            with torch.inference_mode():
                self.predictor.set_image(image)
            self.image_set = True

    def predict(self, points, labels, box=None):
        if not self.image_set or (not points and box is None):
            return None, None

        point_coords = np.array(points, dtype=np.float32) if points else None
        point_labels = np.array(labels, dtype=np.int32) if points else None
        box_array = np.array(box, dtype=np.float32) if box is not None else None

        with torch.inference_mode(), torch.autocast(
            self.device.type,
            dtype=torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        ):
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_array,
                multimask_output=True,
            )

        scores = np.array(scores)
        masks = np.array(masks)

        sorted_indices = np.argsort(scores)[::-1]
        return masks[sorted_indices], scores[sorted_indices]


# ==========================================
# 4. I/O AND PROGRESS
# ==========================================

def read_image(path: str):
    profile = None

    # 1. Special support for RAW digital negatives (.DNG)
    if path.lower().endswith('.dng'):
        try:
            import rawpy
            with rawpy.imread(path) as raw:
                # Develops the RAW into accurate RGB colors
                img_array = raw.postprocess()
            return np.ascontiguousarray(img_array), None
        except ImportError:
            print("Error: the rawpy library is missing. Run: pip install rawpy")
            return None, None
        except Exception as e:
            print(f"Error opening the DNG file: {e}")
            return None, None

    # 2. Support for multispectral TIFs (needs rasterio)
    img_array = None
    if rasterio is not None:
        try:
            with rasterio.open(path) as src:
                profile = src.profile
                if src.count >= 3:
                    r, g, b = src.read(1), src.read(2), src.read(3)
                    img_array = np.dstack((r, g, b))
                else:
                    img_array = src.read(1)
                    img_array = np.dstack((img_array, img_array, img_array))
        except Exception:
            img_array = None
            profile = None

    # 3. Support for common JPG/PNG
    if img_array is None:
        img_array = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_array is None:
            return None, None
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

    if img_array.dtype != np.uint8:
        img_array = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    return np.ascontiguousarray(img_array), profile


def read_mask(path: str):
    """Returns the saved mask as uint8 labels (0/1/2/3), or None."""
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if mask is None and rasterio is not None:
        try:
            with rasterio.open(path) as src:
                mask = src.read(1)
        except Exception:
            return None

    if mask is None:
        return None

    if mask.ndim == 3:
        mask = mask[..., 0]

    mask = mask.astype(np.uint8)
    mask[mask > CLASS_MAX] = CLASS_BACKGROUND
    return mask


def save_mask(mask_array, output_path, profile=None):
    mask_array = mask_array.astype(np.uint8)
    if profile and rasterio is not None:
        profile = profile.copy()
        profile.pop('photometric', None)
        profile.update(driver='GTiff', dtype=rasterio.uint8, count=1, compress='lzw')
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(mask_array, 1)
    else:
        cv2.imwrite(output_path, mask_array)


def save_overlay(image, mask_array, output_path):
    colored = np.zeros_like(image)
    for cls, rgb in CLASS_RGB.items():
        colored[mask_array == cls] = rgb

    overlay_img = cv2.addWeighted(image, 0.6, colored, 0.4, 0)
    cv2.imwrite(output_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))


class ProgressManager:

    def __init__(self, base_folder, annotator=None):
        self.metadata_dir = os.path.join(base_folder, "metadata")
        name = "progress_sam.json" if not annotator else f"progress_sam_{annotator}.json"
        self.progress_file = os.path.join(self.metadata_dir, name)
        os.makedirs(self.metadata_dir, exist_ok=True)

    def load_progress(self):
        if os.path.exists(self.progress_file):
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {"current_image": 0, "completed": []}

    def save_progress(self, current_index, completed_list):
        with open(self.progress_file, 'w') as f:
            json.dump({"current_image": current_index, "completed": completed_list}, f, indent=4)

    def set_current(self, current_index):
        prog = self.load_progress()
        self.save_progress(current_index, prog.get("completed", []))

    def mark_completed(self, filename, current_index, completed=True):
        prog = self.load_progress()
        done = prog.get("completed", [])

        if completed and filename not in done:
            done.append(filename)
        elif not completed and filename in done:
            done.remove(filename)

        self.save_progress(current_index, done)


# ==========================================
# 5. EDITABLE MASK (with undo / redo)
# ==========================================

class MaskEditor:
    """
    Single label layer (uint8: 0 background, 1 green, 2 brown, 3 yellow) shared by all
    the tools. "Adding" paints the active class `cls` (over whatever was
    there); "erasing" clears the labels of any class. Operations return the modified box
    (x0, y0, x1, y1) with exclusive x1/y1, or None when nothing changed.
    """

    def __init__(self):
        self.mask = None
        self.image = None
        self.image_blur = None

        self.undo_stack = []
        self.redo_stack = []

        self.dirty = False
        self.cls = CLASS_GREEN

    def reset(self, image, mask=None):
        self.image = image
        self.image_blur = None

        self.undo_stack = []
        self.redo_stack = []
        self.dirty = False

        if image is None:
            self.mask = None
            return

        h, w = image.shape[:2]

        if mask is not None and mask.shape == (h, w):
            self.mask = mask.astype(np.uint8)
        else:
            self.mask = np.zeros((h, w), dtype=np.uint8)

    def has_labels(self):
        return self.mask is not None and bool(self.mask.any())

    def class_fraction(self, cls):
        if self.mask is None or self.mask.size == 0:
            return 0.0
        return float(np.count_nonzero(self.mask == cls)) / self.mask.size

    # ------------------------------------------
    # HISTORY
    # ------------------------------------------

    def push_undo(self):
        self.undo_stack.append(self.mask.copy())

        if len(self.undo_stack) > MAX_UNDO:
            self.undo_stack.pop(0)

        self.redo_stack = []
        self.dirty = True

    def undo(self):
        if not self.undo_stack:
            return False

        self.redo_stack.append(self.mask)
        self.mask = self.undo_stack.pop()
        self.dirty = True
        return True

    def redo(self):
        if not self.redo_stack:
            return False

        self.undo_stack.append(self.mask)
        self.mask = self.redo_stack.pop()
        self.dirty = True
        return True

    # ------------------------------------------
    # OPERATIONS
    # ------------------------------------------

    def _clip_bbox(self, x0, y0, x1, y1):
        h, w = self.mask.shape

        x0 = max(0, int(np.floor(x0)))
        y0 = max(0, int(np.floor(y0)))
        x1 = min(w, int(np.ceil(x1)))
        y1 = min(h, int(np.ceil(y1)))

        if x1 <= x0 or y1 <= y0:
            return None

        return (x0, y0, x1, y1)

    def _draw(self, bbox, draw, add):
        """Rasterises a shape into a patch and applies it inside bbox."""
        x0, y0, x1, y1 = bbox

        patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        draw(patch, (x0, y0))

        sub = self.mask[y0:y1, x0:x1]
        selected = patch > 0

        if add:
            sub[selected] = self.cls
        else:
            sub[selected] = 0

    def paint_line(self, p0, p1, radius, add):
        """Brush stroke. Does not push history (the canvas does it at stroke start)."""
        pt0 = (int(np.floor(p0[0])), int(np.floor(p0[1])))
        pt1 = (int(np.floor(p1[0])), int(np.floor(p1[1])))
        radius = max(1, int(radius))

        bbox = self._clip_bbox(
            min(pt0[0], pt1[0]) - radius - 2,
            min(pt0[1], pt1[1]) - radius - 2,
            max(pt0[0], pt1[0]) + radius + 3,
            max(pt0[1], pt1[1]) + radius + 3
        )

        if bbox is None:
            return None

        def draw(patch, offset):
            a = (pt0[0] - offset[0], pt0[1] - offset[1])
            b = (pt1[0] - offset[0], pt1[1] - offset[1])
            cv2.line(patch, a, b, 1, thickness=radius * 2)
            cv2.circle(patch, a, radius, 1, -1)
            cv2.circle(patch, b, radius, 1, -1)

        self._draw(bbox, draw, add)
        self.dirty = True

        return bbox

    def fill_polygon(self, points, add):
        if len(points) < 3:
            return None

        pts = np.array(
            [[int(np.floor(x)), int(np.floor(y))] for x, y in points],
            dtype=np.int32
        )

        x, y, w, h = cv2.boundingRect(pts.reshape(-1, 1, 2))
        bbox = self._clip_bbox(x, y, x + w + 1, y + h + 1)

        if bbox is None:
            return None

        self.push_undo()

        def draw(patch, offset):
            shifted = (pts - np.array(offset, dtype=np.int32)).reshape(-1, 1, 2)
            cv2.fillPoly(patch, [shifted], 1)

        self._draw(bbox, draw, add)
        return bbox

    def fill_rect(self, x1, y1, x2, y2, add):
        bbox = self._clip_bbox(min(x1, x2), min(y1, y2), max(x1, x2) + 1, max(y1, y2) + 1)

        if bbox is None:
            return None

        x0, y0, x1, y1 = bbox
        region = self.mask[y0:y1, x0:x1]

        if add:
            changed = np.any(region != self.cls)
        else:
            changed = np.any(region > 0)

        if not changed:
            return None

        self.push_undo()
        region[:] = self.cls if add else 0

        return bbox

    def erase_component(self, x, y):
        """Erases the connected region (of the class found there) under (x, y)."""
        cls = self.mask[y, x]

        if cls == 0:
            return None

        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (self.mask == cls).astype(np.uint8), connectivity=8
        )

        component_id = labels[y, x]

        self.push_undo()
        self.mask[labels == component_id] = 0

        sx, sy, sw, sh = stats[component_id, :4]
        return (int(sx), int(sy), int(sx + sw), int(sy + sh))

    def apply_mask(self, mask_bool, add):
        """Adds (paints the active class) or subtracts (any class) a full boolean mask."""
        if add:
            changed = np.any(mask_bool & (self.mask != self.cls))
        else:
            changed = np.any(mask_bool & (self.mask > 0))

        if not changed:
            return None

        self.push_undo()
        self.mask[mask_bool] = self.cls if add else 0

        x, y, w, h = cv2.boundingRect(mask_bool.astype(np.uint8))
        return self._clip_bbox(x, y, x + w, y + h)

    def magic_wand(self, x, y, tolerance, add):
        """
        Selects the connected region with a colour similar to pixel (x, y).
        Returns (bbox, n_pixels) or None.
        """
        if self.image_blur is None:
            self.image_blur = cv2.GaussianBlur(self.image, (5, 5), 0)

        h, w = self.mask.shape

        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        diff = (tolerance, tolerance, tolerance)
        flags = (
            8
            | cv2.FLOODFILL_MASK_ONLY
            | cv2.FLOODFILL_FIXED_RANGE
            | (255 << 8)
        )

        cv2.floodFill(self.image_blur, ff_mask, (x, y), (0, 0, 0), diff, diff, flags)

        region = ff_mask[1:-1, 1:-1] > 0
        bbox = self.apply_mask(region, add)

        if bbox is None:
            return None

        return bbox, int(np.count_nonzero(region))

    def fill_small_holes(self, max_area):
        """
        Fills background holes enclosed by labels and smaller than max_area.
        Each hole takes the class that surrounds it most.
        """
        inverse = (self.mask == 0).astype(np.uint8)

        num, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=4)

        border = set(np.unique(np.concatenate([
            labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
        ])).tolist())

        h, w = self.mask.shape
        kernel = np.ones((3, 3), dtype=np.uint8)
        fills = []

        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= max_area or i in border:
                continue

            x, y, bw, bh = stats[i, :4]
            x0, y0 = max(0, x - 1), max(0, y - 1)
            x1, y1 = min(w, x + bw + 1), min(h, y + bh + 1)

            hole = labels[y0:y1, x0:x1] == i
            ring = cv2.dilate(hole.astype(np.uint8), kernel).astype(bool) & ~hole
            neighbours = self.mask[y0:y1, x0:x1][ring]
            neighbours = neighbours[neighbours > 0]

            if neighbours.size == 0:
                continue

            fills.append((x0, y0, x1, y1, hole, int(np.bincount(neighbours).argmax())))

        if not fills:
            return 0

        self.push_undo()

        for x0, y0, x1, y1, hole, cls in fills:
            self.mask[y0:y1, x0:x1][hole] = cls

        return len(fills)

    def remove_small_components(self, min_area):
        """Removes specks of each class smaller than min_area."""
        removals = []

        for cls in LABEL_CLASSES:
            num, labels, stats, _ = cv2.connectedComponentsWithStats(
                (self.mask == cls).astype(np.uint8), connectivity=8
            )

            small = [
                i for i in range(1, num)
                if stats[i, cv2.CC_STAT_AREA] < min_area
            ]

            if small:
                removals.append((np.isin(labels, small), len(small)))

        if not removals:
            return 0

        self.push_undo()

        for region, _ in removals:
            self.mask[region] = 0

        return sum(count for _, count in removals)

    def clear(self):
        if not self.has_labels():
            return False

        self.push_undo()
        self.mask[:] = 0
        return True


# ==========================================
# 6. CANVAS
# ==========================================

class ImageCanvas(QWidget):

    # The SAM prompts (points / box) changed
    sam_prompt_changed = Signal()

    # The editable mask changed
    mask_changed = Signal()

    brush_size_changed = Signal(int)
    tolerance_changed = Signal(int)
    status_message = Signal(str)

    def __init__(self, editor: MaskEditor):
        super().__init__()

        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)

        self.editor = editor

        self.original_image = None
        self.display_pixmap = None
        self.target_rect = QRectF()

        # Active tool
        self.mode = MODE_BRUSH
        self.brush_radius = BRUSH_DEFAULT
        self.wand_tolerance = WAND_DEFAULT

        # Label layer (RGBA cache)
        self.mask_visible = True
        self.mask_opacity = 110
        self.overlay_rgba = None
        self.overlay_qimage = None

        # SAM prompts
        self.points = []
        self.sam_box = None
        self.sam_qimage = None

        # Zoom and pan
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)

        # Current drag: pan | paint | lasso | box | erase_rect
        self.drag_action = None
        self.drag_start = QPointF()
        self.drag_current = QPointF()
        self.pan_start_offset = QPointF()

        self.paint_value = 1  # 1 = add the active class, 0 = erase it
        self.last_paint_pt = None
        self.last_stroke_end = None
        self.lasso_points = []

        # Polygon under construction (image coordinates)
        self.polygon_points = []
        self.polygon_add = True

        self.mouse_pos = None

    # ==========================================
    # IMAGE
    # ==========================================

    def set_image(self, image):
        self.original_image = image

        self.points = []
        self.sam_box = None
        self.sam_qimage = None

        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)

        self.drag_action = None
        self.last_paint_pt = None
        self.last_stroke_end = None
        self.lasso_points = []
        self.polygon_points = []

        self.overlay_rgba = None
        self.overlay_qimage = None

        if image is None:
            self.display_pixmap = None
        else:
            h, w, ch = image.shape
            q_img = QImage(image.data, w, h, ch * w, QImage.Format_RGB888)
            self.display_pixmap = QPixmap.fromImage(q_img).copy()
            self.refresh_overlay()

        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self.drag_action = None
        self.lasso_points = []
        self.polygon_points = []
        self.update()

    def set_brush_radius(self, radius):
        radius = max(BRUSH_MIN, min(BRUSH_MAX, int(radius)))

        if radius != self.brush_radius:
            self.brush_radius = radius
            self.brush_size_changed.emit(radius)
            self.update()

    def set_wand_tolerance(self, tolerance):
        tolerance = max(WAND_MIN, min(WAND_MAX, int(tolerance)))

        if tolerance != self.wand_tolerance:
            self.wand_tolerance = tolerance
            self.tolerance_changed.emit(tolerance)
            self.update()

    def set_mask_opacity(self, opacity):
        self.mask_opacity = int(opacity)
        self.refresh_overlay()

    def set_mask_visible(self, visible):
        self.mask_visible = bool(visible)
        self.update()

    # ==========================================
    # LABEL LAYER
    # ==========================================

    def refresh_overlay(self, bbox=None):
        """Updates the RGBA cache of the mask (only the box when given)."""
        mask = self.editor.mask

        if mask is None:
            self.overlay_rgba = None
            self.overlay_qimage = None
            self.update()
            return

        h, w = mask.shape

        if self.overlay_rgba is None or self.overlay_rgba.shape[:2] != (h, w):
            self.overlay_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            bbox = None

        if bbox is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            x0, y0, x1, y1 = bbox

        lut = np.zeros((CLASS_MAX + 1, 4), dtype=np.uint8)
        for cls, rgb in CLASS_RGB.items():
            lut[cls] = (*rgb, self.mask_opacity)

        self.overlay_rgba[y0:y1, x0:x1] = lut[mask[y0:y1, x0:x1]]

        self.overlay_qimage = QImage(
            self.overlay_rgba.data, w, h, w * 4, QImage.Format_RGBA8888
        )

        self.update()

    # ==========================================
    # SAM PROPOSAL
    # ==========================================

    def set_sam_mask(self, mask):
        if mask is None:
            self.sam_qimage = None
            self.update()
            return

        mask_bool = np.squeeze(mask).astype(bool)

        if mask_bool.ndim != 2:
            self.sam_qimage = None
            self.update()
            return

        h, w = mask_bool.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[mask_bool] = COLOR_SAM_RGBA

        self.sam_qimage = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()

        self.update()

    def get_sam_prompts(self):
        return (
            [(p[0], p[1]) for p in self.points],
            [p[2] for p in self.points],
            self.sam_box
        )

    def has_sam_prompts(self):
        return bool(self.points) or self.sam_box is not None

    def remove_last_prompt(self):
        if self.points:
            self.points.pop()
            self.update()
            return True

        if self.sam_box is not None:
            self.sam_box = None
            self.update()
            return True

        return False

    def clear_sam(self):
        self.points = []
        self.sam_box = None
        self.sam_qimage = None
        self.update()

    # ==========================================
    # POLYGON
    # ==========================================

    def has_polygon(self):
        return bool(self.polygon_points)

    def remove_last_polygon_vertex(self):
        if not self.polygon_points:
            return False

        self.polygon_points.pop()
        self.update()
        return True

    def cancel_polygon(self):
        if not self.polygon_points:
            return False

        self.polygon_points = []
        self.update()
        return True

    def close_polygon(self):
        """Fills (or erases) the polygon outlined so far."""
        points = self.polygon_points
        add = self.polygon_add

        self.polygon_points = []
        self.update()

        if len(points) < 3:
            self.status_message.emit("A polygon needs at least 3 vertices.")
            return False

        bbox = self.editor.fill_polygon(points, add)

        if bbox is None:
            self.status_message.emit("The polygon did not change any pixel.")
            return False

        self.refresh_overlay(bbox)
        self.mask_changed.emit()
        self.status_message.emit(
            f"Polygon {'filled' if add else 'erased'} ({len(points)} vertices)."
        )
        return True

    def near_first_vertex(self, pos):
        if len(self.polygon_points) < 3:
            return False

        first = self.image_to_screen(*self.polygon_points[0])
        return math.hypot(pos.x() - first.x(), pos.y() - first.y()) <= POLYGON_CLOSE_PX

    # ==========================================
    # IMAGE RECTANGLE
    # ==========================================

    def calculate_target_rect(self):
        if self.display_pixmap is None:
            return QRectF()

        canvas_width = self.width()
        canvas_height = self.height()

        image_width = self.display_pixmap.width()
        image_height = self.display_pixmap.height()

        if image_width <= 0 or image_height <= 0:
            return QRectF()

        base_scale = min(
            canvas_width / float(image_width),
            canvas_height / float(image_height)
        )

        scale = base_scale * self.zoom_factor

        new_width = image_width * scale
        new_height = image_height * scale

        x = (canvas_width - new_width) / 2.0 + self.pan_offset.x()
        y = (canvas_height - new_height) / 2.0 + self.pan_offset.y()

        return QRectF(x, y, new_width, new_height)

    def image_scale(self):
        if self.original_image is None:
            return 1.0
        rect = self.calculate_target_rect()
        return rect.width() / float(self.original_image.shape[1])

    # ==========================================
    # SCREEN <-> ORIGINAL IMAGE CONVERSION
    # ==========================================

    def inside_image(self, screen_x, screen_y):
        return self.calculate_target_rect().contains(screen_x, screen_y)

    def screen_to_image(self, screen_x, screen_y, clamp=True):
        """Continuous (float) coordinates in the original image."""
        if self.original_image is None:
            return None

        rect = self.calculate_target_rect()

        if rect.width() <= 0 or rect.height() <= 0:
            return None

        image_height, image_width = self.original_image.shape[:2]

        x = (screen_x - rect.x()) / rect.width() * image_width
        y = (screen_y - rect.y()) / rect.height() * image_height

        if clamp:
            x = max(0.0, min(image_width - 1.0, x))
            y = max(0.0, min(image_height - 1.0, y))

        return x, y

    def screen_to_pixel(self, screen_x, screen_y):
        """Integer pixel inside the image, or (None, None) when outside."""
        if not self.inside_image(screen_x, screen_y):
            return None, None

        pt = self.screen_to_image(screen_x, screen_y)

        if pt is None:
            return None, None

        return int(pt[0]), int(pt[1])

    def image_to_screen(self, x, y):
        rect = self.calculate_target_rect()
        scale = self.image_scale()
        return QPointF(rect.x() + x * scale, rect.y() + y * scale)

    # ==========================================
    # ZOOM
    # ==========================================

    def reset_zoom(self):
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self.update()

    def zoom_at(self, position, delta):
        old_target = self.calculate_target_rect()

        if old_target.isNull() or old_target.width() <= 0:
            return

        mouse_x = position.x()
        mouse_y = position.y()

        # Relative coordinate of the cursor inside the image
        relative_x = (mouse_x - old_target.x()) / old_target.width()
        relative_y = (mouse_y - old_target.y()) / old_target.height()

        old_zoom = self.zoom_factor

        if delta > 0:
            self.zoom_factor *= 1.15
        else:
            self.zoom_factor /= 1.15

        self.zoom_factor = max(ZOOM_MIN, min(ZOOM_MAX, self.zoom_factor))

        if self.zoom_factor == old_zoom:
            return

        # Keep the same image point under the cursor
        new_target = self.calculate_target_rect()

        self.pan_offset += QPointF(
            mouse_x - (new_target.x() + relative_x * new_target.width()),
            mouse_y - (new_target.y() + relative_y * new_target.height())
        )

        self.update()

    def wheelEvent(self, event):
        if self.display_pixmap is None:
            return

        delta = event.angleDelta().y()

        if delta == 0:
            return

        ctrl = bool(event.modifiers() & Qt.ControlModifier)

        # Wheel = brush / eraser size
        if self.mode in (MODE_BRUSH, MODE_ERASER) and not ctrl:
            step = max(1, int(round(self.brush_radius * 0.15)))
            self.set_brush_radius(self.brush_radius + (step if delta > 0 else -step))
            event.accept()
            return

        # Wheel = wand tolerance
        if self.mode == MODE_WAND and not ctrl:
            self.set_wand_tolerance(self.wand_tolerance + (1 if delta > 0 else -1))
            event.accept()
            return

        # Wheel = zoom
        self.zoom_at(event.position(), delta)
        event.accept()

    # ==========================================
    # PAINTING
    # ==========================================

    def class_qcolor(self, alpha=255):
        r, g, b = CLASS_RGB[self.editor.cls]
        return QColor(r, g, b, alpha)

    def paintEvent(self, event):
        painter = QPainter(self)

        if self.display_pixmap is None:
            painter.setPen(QColor(150, 150, 150))
            painter.drawText(self.rect(), Qt.AlignCenter, "Open an image folder to start.")
            return

        self.target_rect = self.calculate_target_rect()
        scale = self.image_scale()

        # Image (smoothed only when zooming out; zoomed in shows the real pixels)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, scale < 1.0)
        painter.drawPixmap(self.target_rect, self.display_pixmap, QRectF(self.display_pixmap.rect()))
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)

        # Editable mask
        if self.mask_visible and self.overlay_qimage is not None:
            painter.drawImage(self.target_rect, self.overlay_qimage)

        # Temporary SAM proposal
        if self.sam_qimage is not None:
            painter.drawImage(self.target_rect, self.sam_qimage)

        painter.setRenderHint(QPainter.Antialiasing)

        # SAM points
        for x, y, label in self.points:
            center = self.image_to_screen(x + 0.5, y + 0.5)
            color = QColor(0, 255, 0) if label == 1 else QColor(255, 0, 0)

            painter.setPen(QPen(QColor(0, 0, 0), 2))
            painter.setBrush(color)
            painter.drawEllipse(center, 6, 6)

        # SAM box
        painter.setBrush(Qt.NoBrush)

        if self.sam_box is not None:
            x1, y1, x2, y2 = self.sam_box
            painter.setPen(QPen(QColor(255, 220, 0), 2))
            painter.drawRect(QRectF(
                self.image_to_screen(x1, y1),
                self.image_to_screen(x2 + 1, y2 + 1)
            ))

        if self.drag_action in ("box", "erase_rect"):
            rect = QRectF(self.drag_start, self.drag_current).normalized()

            if self.drag_action == "box":
                painter.setPen(QPen(QColor(255, 220, 0), 2, Qt.DashLine))
                painter.setBrush(QColor(255, 220, 0, 30))
            else:
                painter.setPen(QPen(QColor(255, 80, 80), 2, Qt.DashLine))
                painter.setBrush(QColor(255, 0, 0, 50))

            painter.drawRect(rect)

        # Lasso in progress
        if self.drag_action == "lasso" and len(self.lasso_points) > 1:
            polygon = QPolygonF([self.image_to_screen(x, y) for x, y in self.lasso_points])

            if self.paint_value:
                painter.setPen(QPen(self.class_qcolor(), 2, Qt.DashLine))
                painter.setBrush(self.class_qcolor(50))
            else:
                painter.setPen(QPen(QColor(255, 80, 80), 2, Qt.DashLine))
                painter.setBrush(QColor(255, 0, 0, 50))

            painter.drawPolygon(polygon)

        # Polygon in progress
        if self.polygon_points:
            self.paint_polygon(painter)

        # Brush cursor
        if (
            self.mode in (MODE_BRUSH, MODE_ERASER)
            and self.mouse_pos is not None
            and self.drag_action != "pan"
        ):
            radius = max(2.0, self.brush_radius * scale)

            erasing = (
                self.paint_value == 0
                if self.drag_action == "paint"
                else self.mode == MODE_ERASER
            )

            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 200), 3))
            painter.drawEllipse(self.mouse_pos, radius, radius)
            painter.setPen(QPen(
                QColor(255, 90, 90) if erasing else QColor(255, 255, 255), 1
            ))
            painter.drawEllipse(self.mouse_pos, radius, radius)

        if self.mode == MODE_WAND and self.mouse_pos is not None:
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(
                self.mouse_pos + QPointF(12, -10),
                f"tol {self.wand_tolerance}"
            )

    def paint_polygon(self, painter):
        screen = [self.image_to_screen(x, y) for x, y in self.polygon_points]
        color = self.class_qcolor() if self.polygon_add else QColor(255, 80, 80)
        fill = self.class_qcolor(50) if self.polygon_add else QColor(255, 0, 0, 50)

        # Translucent preview of what closing the polygon would fill
        preview = list(screen)
        if self.mouse_pos is not None and self.drag_action != "pan":
            preview.append(self.mouse_pos)

        if len(preview) >= 3:
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill)
            painter.drawPolygon(QPolygonF(preview))

        # Edges placed so far, then a dashed rubber band to the cursor
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 200), 4))
        painter.drawPolyline(QPolygonF(screen))
        painter.setPen(QPen(color, 2))
        painter.drawPolyline(QPolygonF(screen))

        if self.mouse_pos is not None and self.drag_action != "pan":
            painter.setPen(QPen(color, 1, Qt.DashLine))
            painter.drawLine(screen[-1], self.mouse_pos)

        # Vertices (the first one grows when a click would close the polygon)
        closing = self.mouse_pos is not None and self.near_first_vertex(self.mouse_pos)

        painter.setPen(QPen(QColor(0, 0, 0), 2))
        for i, point in enumerate(screen):
            if i == 0:
                painter.setBrush(QColor(255, 220, 0))
                radius = 9 if closing else 6
            else:
                painter.setBrush(color)
                radius = 4

            painter.drawEllipse(point, radius, radius)

    # ==========================================
    # MOUSE
    # ==========================================

    def mousePressEvent(self, event: QMouseEvent):
        if self.original_image is None or self.display_pixmap is None:
            return

        self.setFocus()

        pos = event.position()
        button = event.button()
        modifiers = event.modifiers()

        # Middle button = pan
        if button == Qt.MiddleButton:
            self.drag_action = "pan"
            self.drag_start = QPointF(pos)
            self.pan_start_offset = QPointF(self.pan_offset)
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if button not in (Qt.LeftButton, Qt.RightButton):
            return

        if self.mode == MODE_SAM:
            self.press_sam(pos, button, modifiers)

        elif self.mode in (MODE_BRUSH, MODE_ERASER):
            self.press_brush(pos, button, modifiers)

        elif self.mode == MODE_LASSO:
            self.press_lasso(pos, button)

        elif self.mode == MODE_WAND:
            self.press_wand(pos, button)

        elif self.mode == MODE_POLYGON:
            self.press_polygon(pos, button)

        event.accept()

    # ------------------------------------------
    # SAM
    # ------------------------------------------

    def press_sam(self, pos, button, modifiers):
        shift = bool(modifiers & Qt.ShiftModifier)
        ctrl = bool(modifiers & Qt.ControlModifier)

        if not self.inside_image(pos.x(), pos.y()):
            return

        # Shift + left click = erase the whole region under the cursor
        if button == Qt.LeftButton and shift:
            x, y = self.screen_to_pixel(pos.x(), pos.y())
            bbox = self.editor.erase_component(x, y)

            if bbox is None:
                self.status_message.emit("There is no label at this point.")
                return

            self.refresh_overlay(bbox)
            self.mask_changed.emit()
            self.status_message.emit(f"Region erased from ({x}, {y}).")
            return

        # Shift + right drag = erase box
        # Ctrl + left drag = box for SAM
        if (button == Qt.RightButton and shift) or (button == Qt.LeftButton and ctrl):
            self.drag_action = "erase_rect" if shift else "box"
            self.drag_start = QPointF(pos)
            self.drag_current = QPointF(pos)
            self.update()
            return

        # Left click = positive, right click = negative
        x, y = self.screen_to_pixel(pos.x(), pos.y())
        label = 1 if button == Qt.LeftButton else 0

        self.points.append((x, y, label))
        self.update()
        self.sam_prompt_changed.emit()

    # ------------------------------------------
    # BRUSH / ERASER
    # ------------------------------------------

    def press_brush(self, pos, button, modifiers):
        pt = self.screen_to_image(pos.x(), pos.y(), clamp=False)

        if pt is None:
            return

        if self.mode == MODE_BRUSH:
            self.paint_value = 1 if button == Qt.LeftButton else 0
        else:
            self.paint_value = 0 if button == Qt.LeftButton else 1

        # Shift + click = straight line from the end of the previous stroke
        start = pt

        if modifiers & Qt.ShiftModifier and self.last_stroke_end is not None:
            start = self.last_stroke_end

        # A SAM proposal is not part of the mask until it is accepted
        if self.sam_qimage is not None:
            self.status_message.emit(
                "A SAM proposal is pending: press A to accept it before editing it."
            )

        self.editor.push_undo()

        bbox = self.editor.paint_line(start, pt, self.brush_radius, self.paint_value)

        if bbox is not None:
            self.refresh_overlay(bbox)

        self.drag_action = "paint"
        self.last_paint_pt = pt

    # ------------------------------------------
    # LASSO
    # ------------------------------------------

    def press_lasso(self, pos, button):
        pt = self.screen_to_image(pos.x(), pos.y())

        if pt is None:
            return

        self.paint_value = 1 if button == Qt.LeftButton else 0
        self.lasso_points = [pt]
        self.drag_action = "lasso"
        self.update()

    # ------------------------------------------
    # WAND
    # ------------------------------------------

    def press_wand(self, pos, button):
        x, y = self.screen_to_pixel(pos.x(), pos.y())

        if x is None:
            return

        add = button == Qt.LeftButton

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            result = self.editor.magic_wand(x, y, self.wand_tolerance, add)
        finally:
            QApplication.restoreOverrideCursor()

        if result is None:
            self.status_message.emit("The wand did not change any pixel.")
            return

        bbox, n_pixels = result

        self.refresh_overlay(bbox)
        self.mask_changed.emit()

        action = "added" if add else "removed"
        self.status_message.emit(
            f"Wand: {n_pixels} px {action} (tolerance {self.wand_tolerance})."
        )

    # ------------------------------------------
    # POLYGON
    # ------------------------------------------

    def press_polygon(self, pos, button):
        pt = self.screen_to_image(pos.x(), pos.y())

        if pt is None:
            return

        if not self.polygon_points:
            # The button that places the first vertex decides fill / erase
            self.polygon_add = button == Qt.LeftButton
        elif self.near_first_vertex(pos):
            self.close_polygon()
            return

        self.polygon_points.append(pt)
        self.update()

        self.status_message.emit(
            f"Polygon: {len(self.polygon_points)} vertices "
            f"({'fill' if self.polygon_add else 'erase'}). "
            "Click the first vertex, double click or press A to close."
        )

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        # Middle double click resets zoom/pan
        if event.button() == Qt.MiddleButton:
            self.reset_zoom()
            return

        # Double click closes the polygon (the first click already placed the last vertex)
        if (
            self.mode == MODE_POLYGON
            and self.polygon_points
            and event.button() in (Qt.LeftButton, Qt.RightButton)
        ):
            self.close_polygon()
            event.accept()
            return

        # Any other tool: a fast second click is a normal click
        self.mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position()
        self.mouse_pos = QPointF(pos)

        # Pan with the middle button
        if self.drag_action == "pan":
            self.pan_offset = self.pan_start_offset + (pos - self.drag_start)
            self.update()
            return

        # Brush stroke
        if self.drag_action == "paint":
            pt = self.screen_to_image(pos.x(), pos.y(), clamp=False)

            if pt is not None:
                bbox = self.editor.paint_line(
                    self.last_paint_pt, pt, self.brush_radius, self.paint_value
                )
                self.last_paint_pt = pt

                if bbox is not None:
                    self.refresh_overlay(bbox)

            return

        # Lasso
        if self.drag_action == "lasso":
            pt = self.screen_to_image(pos.x(), pos.y())

            if pt is not None:
                last = self.lasso_points[-1]

                if abs(pt[0] - last[0]) + abs(pt[1] - last[1]) >= 1.0:
                    self.lasso_points.append(pt)

            self.update()
            return

        # Boxes
        if self.drag_action in ("box", "erase_rect"):
            self.drag_current = QPointF(pos)
            self.update()
            return

        # Only repaint to move the brush / wand cursor and the polygon rubber band
        if self.mode in (MODE_BRUSH, MODE_ERASER, MODE_WAND) or self.polygon_points:
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        action = self.drag_action
        button = event.button()

        # End pan
        if action == "pan" and button == Qt.MiddleButton:
            self.drag_action = None
            self.setCursor(Qt.CrossCursor)
            return

        if action is None or button == Qt.MiddleButton:
            return

        self.drag_action = None

        # End stroke
        if action == "paint":
            self.last_stroke_end = self.last_paint_pt
            self.last_paint_pt = None
            self.mask_changed.emit()

        # Close lasso
        elif action == "lasso":
            points = self.lasso_points
            self.lasso_points = []

            bbox = self.editor.fill_polygon(points, self.paint_value)

            if bbox is not None:
                self.refresh_overlay(bbox)
                self.mask_changed.emit()

        # Boxes
        elif action in ("box", "erase_rect"):
            rect = QRectF(self.drag_start, self.drag_current).normalized()

            p1 = self.screen_to_image(rect.left(), rect.top())
            p2 = self.screen_to_image(rect.right(), rect.bottom())

            if p1 is not None and p2 is not None:
                x1, y1 = int(p1[0]), int(p1[1])
                x2, y2 = int(p2[0]), int(p2[1])

                if abs(x2 - x1) > 1 and abs(y2 - y1) > 1:

                    if action == "box":
                        self.sam_box = (x1, y1, x2, y2)
                        self.sam_prompt_changed.emit()
                    else:
                        bbox = self.editor.fill_rect(x1, y1, x2, y2, False)

                        if bbox is None:
                            self.status_message.emit("The box did not contain labels.")
                        else:
                            self.refresh_overlay(bbox)
                            self.mask_changed.emit()

        self.update()

    def leaveEvent(self, event):
        self.mouse_pos = None
        self.update()
        super().leaveEvent(event)


# ==========================================
# 7. MAIN WINDOW
# ==========================================

class MainWindow(QMainWindow):

    def __init__(self, annotator=None, mask_root=DEFAULT_MASK_ROOT):
        super().__init__()

        self.annotator = annotator
        self.mask_root = mask_root
        self.auto_mask_folder = None
        self.window_title = (
            f"{WINDOW_TITLE} - annotator: {annotator}" if annotator else WINDOW_TITLE
        )

        self.setWindowTitle(self.window_title)
        self.resize(1300, 850)

        # SAM is optional
        self.predictor = None
        self.sam_error = None

        try:
            self.predictor = SAM2Predictor()
        except Exception as e:
            self.sam_error = str(e)
            print(f"SAM 2 not available, manual labeling only: {e}")

        self.sam_image_ready = False

        self.image_folder = None
        self.base_folder = None
        self.mask_folder = None
        self.overlay_folder = None

        self.image_files = []

        self.current_index = -1
        self.current_image_path = None

        self.current_profile = None
        self.current_img_array = None

        self.current_masks = None
        self.current_scores = None
        self.selected_mask_idx = 0

        self.progress_manager = None

        self.editor = MaskEditor()

        self.setup_ui()
        self.setup_shortcuts()

        self.set_mode(MODE_SAM if self.predictor else MODE_BRUSH)

        if self.predictor is None:
            self.lbl_status.setText(
                "SAM 2 not available: manual mode. Open a folder to start."
            )

    # ==========================================
    # UI
    # ==========================================

    def make_button(self, text, slot, tooltip=None, checkable=False):
        button = QPushButton(text)
        button.setFocusPolicy(Qt.NoFocus)
        button.setCheckable(checkable)

        if tooltip:
            button.setToolTip(tooltip)

        if slot is not None:
            button.clicked.connect(slot)

        return button

    @staticmethod
    def make_separator():
        line = QFrame()
        line.setFrameShape(QFrame.VLine)
        line.setStyleSheet("color: #5a5e61;")
        return line

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout(central_widget)

        # ---- Row 1: files and navigation ----
        toolbar = QHBoxLayout()

        self.btn_open = self.make_button("Open folder", self.select_folder)
        self.btn_prev = self.make_button("Previous", self.prev_image, "Left arrow")
        self.btn_next = self.make_button("Next", self.next_image, "Right arrow")
        self.btn_next_unlabeled = self.make_button(
            "Next unlabeled", self.next_unlabeled_image,
            "Jumps to the next image that has no mask (U)"
        )
        self.btn_save = self.make_button(
            "Save", lambda: self.save_current(go_next=False), "Enter / Ctrl+S"
        )
        self.btn_save_next = self.make_button(
            "Save and next", lambda: self.save_current(go_next=True), "Shift+Enter"
        )
        self.btn_undo = self.make_button("Undo", self.undo, "Ctrl+Z")
        self.btn_redo = self.make_button("Redo", self.redo, "Ctrl+Y")
        self.btn_reset_zoom = self.make_button("Reset zoom", None, "R / Ctrl+0")
        self.btn_delete = self.make_button("Delete image", self.delete_current_image)

        self.btn_delete.setStyleSheet("background-color: #ffcccc; color: #800000;")

        # The images are the shared dataset ("plant_dataset"): never deleted here
        self.btn_delete.setEnabled(False)
        self.btn_delete.setToolTip("Disabled in the 3-class labeler: the images are the shared dataset")

        self.chk_autosave = QCheckBox("Autosave when navigating")
        self.chk_autosave.setFocusPolicy(Qt.NoFocus)

        for widget in (
            self.btn_open, self.btn_prev, self.btn_next, self.btn_next_unlabeled,
            self.btn_save, self.btn_save_next, self.btn_undo, self.btn_redo,
            self.btn_reset_zoom, self.btn_delete
        ):
            toolbar.addWidget(widget)

        toolbar.addWidget(self.chk_autosave)
        toolbar.addStretch()

        layout.addLayout(toolbar)

        # ---- Row 2: class and tools ----
        tools = QHBoxLayout()

        tools.addWidget(QLabel("Class:"))
        self.combo_class = QComboBox()
        for cls, text in (
            (CLASS_GREEN, "1: Good Plant (Green) [G]"),
            (CLASS_BROWN, "2: Necrosis / Dry (Brown) [D]"),
            (CLASS_YELLOW, "3: Chlorosis (Yellow) [Y]"),
        ):
            swatch = QPixmap(14, 14)
            swatch.fill(QColor(*CLASS_RGB[cls]))
            self.combo_class.addItem(QIcon(swatch), text, cls)
        self.combo_class.setFocusPolicy(Qt.NoFocus)
        self.combo_class.setStyleSheet("font-weight: bold; background-color: #2d6a4f;")
        tools.addWidget(self.combo_class)

        tools.addWidget(self.make_separator())
        tools.addWidget(QLabel("Tool:"))

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons = {}

        for mode, text in (
            (MODE_SAM, "SAM (S)"),
            (MODE_BRUSH, "Brush (B)"),
            (MODE_ERASER, "Eraser (E)"),
            (MODE_LASSO, "Lasso (L)"),
            (MODE_WAND, "Wand (W)"),
            (MODE_POLYGON, "Polygon (P)"),
        ):
            button = self.make_button(
                text, lambda checked=False, m=mode: self.set_mode(m),
                MODE_HELP[mode], checkable=True
            )
            self.mode_group.addButton(button)
            self.mode_buttons[mode] = button
            tools.addWidget(button)

        if self.predictor is None:
            self.mode_buttons[MODE_SAM].setEnabled(False)
            self.mode_buttons[MODE_SAM].setToolTip(
                f"SAM 2 not available: {self.sam_error}"
            )

        tools.addWidget(self.make_separator())

        tools.addWidget(QLabel("Brush radius:"))
        self.spin_brush = QSpinBox()
        self.spin_brush.setRange(BRUSH_MIN, BRUSH_MAX)
        self.spin_brush.setValue(BRUSH_DEFAULT)
        self.spin_brush.setSuffix(" px")
        self.spin_brush.setFocusPolicy(Qt.ClickFocus)
        tools.addWidget(self.spin_brush)

        tools.addWidget(QLabel("Tolerance:"))
        self.spin_tolerance = QSpinBox()
        self.spin_tolerance.setRange(WAND_MIN, WAND_MAX)
        self.spin_tolerance.setValue(WAND_DEFAULT)
        self.spin_tolerance.setFocusPolicy(Qt.ClickFocus)
        tools.addWidget(self.spin_tolerance)

        tools.addWidget(self.make_separator())

        tools.addWidget(QLabel("Opacity:"))
        self.slider_opacity = QSlider(Qt.Horizontal)
        self.slider_opacity.setRange(20, 230)
        self.slider_opacity.setValue(110)
        self.slider_opacity.setFixedWidth(100)
        self.slider_opacity.setFocusPolicy(Qt.NoFocus)
        tools.addWidget(self.slider_opacity)

        self.chk_show_mask = QCheckBox("Show mask (V)")
        self.chk_show_mask.setChecked(True)
        self.chk_show_mask.setFocusPolicy(Qt.NoFocus)
        tools.addWidget(self.chk_show_mask)

        tools.addStretch()

        layout.addLayout(tools)

        # ---- Row 3: SAM actions and cleanup ----
        actions = QHBoxLayout()

        self.btn_accept_sam = self.make_button(
            "Accept SAM (A)", lambda: self.accept_action(1),
            "Adds the SAM proposal to the current class (A / Space)"
        )
        self.btn_subtract_sam = self.make_button(
            "Subtract SAM", lambda: self.accept_sam_proposal(0),
            "Removes the SAM proposal area from the mask, any class (Shift+A)"
        )
        self.btn_next_mask = self.make_button("Next mask (M)", self.cycle_masks)
        self.btn_clear_sam = self.make_button("Clear SAM (Esc)", self.cancel_pending)

        for widget in (
            self.btn_accept_sam, self.btn_subtract_sam,
            self.btn_next_mask, self.btn_clear_sam
        ):
            actions.addWidget(widget)

        actions.addWidget(QLabel("SAM shape:"))
        self.combo_granularity = QComboBox()
        self.combo_granularity.addItem("Part (smallest)", GRANULARITY_PART)
        self.combo_granularity.addItem("Best score", GRANULARITY_BEST)
        self.combo_granularity.addItem("Whole (largest)", GRANULARITY_WHOLE)
        self.combo_granularity.setFocusPolicy(Qt.NoFocus)
        self.combo_granularity.setToolTip(
            "Which SAM candidate is shown first. 'Part' selects only the shape "
            "under the click; M cycles through the other candidates."
        )
        self.combo_granularity.currentIndexChanged.connect(self.run_prediction)
        actions.addWidget(self.combo_granularity)

        # Subtract / next mask / clear need SAM; accept also closes polygons
        for widget in (self.btn_subtract_sam, self.btn_next_mask, self.combo_granularity):
            widget.setEnabled(self.predictor is not None)

        actions.addWidget(self.make_separator())

        actions.addWidget(QLabel("Cleanup below:"))
        self.spin_clean_area = QSpinBox()
        self.spin_clean_area.setRange(1, 1000000)
        self.spin_clean_area.setValue(CLEAN_AREA_DEFAULT)
        self.spin_clean_area.setSuffix(" px")
        self.spin_clean_area.setFocusPolicy(Qt.ClickFocus)
        actions.addWidget(self.spin_clean_area)

        self.btn_fill_holes = self.make_button(
            "Fill holes (H)", self.fill_holes,
            "Fills background holes enclosed by labels smaller than the given area"
        )
        self.btn_remove_noise = self.make_button(
            "Remove noise (N)", self.remove_noise,
            "Removes loose specks smaller than the given area"
        )
        self.btn_clear_labels = self.make_button(
            "Clear all labels", self.clear_all_labels
        )

        actions.addWidget(self.btn_fill_holes)
        actions.addWidget(self.btn_remove_noise)
        actions.addWidget(self.btn_clear_labels)
        actions.addStretch()

        layout.addLayout(actions)

        # ---- Canvas ----
        self.canvas = ImageCanvas(self.editor)

        self.canvas.sam_prompt_changed.connect(self.run_prediction)
        self.canvas.mask_changed.connect(self.on_mask_changed)
        self.canvas.status_message.connect(self.update_status)
        self.canvas.brush_size_changed.connect(self.sync_brush_spin)
        self.canvas.tolerance_changed.connect(self.sync_tolerance_spin)

        layout.addWidget(self.canvas, 1)

        # ---- Bottom bar ----
        bottom = QHBoxLayout()

        self.lbl_info = QLabel("Image: - / - | Labeled: -")
        self.lbl_file = QLabel("File: None")
        self.lbl_status = QLabel("Ready. Open a folder to start.")

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)

        bottom.addWidget(self.lbl_info)
        bottom.addWidget(self.lbl_file)
        bottom.addStretch()
        bottom.addWidget(self.lbl_status)
        bottom.addWidget(self.progress_bar)

        layout.addLayout(bottom)

        self.lbl_help = QLabel()
        self.lbl_help.setWordWrap(True)
        self.lbl_help.setStyleSheet("color: gray;")
        layout.addWidget(self.lbl_help)

        # ---- Connections ----
        self.btn_reset_zoom.clicked.connect(self.canvas.reset_zoom)
        self.spin_brush.valueChanged.connect(self.canvas.set_brush_radius)
        self.spin_tolerance.valueChanged.connect(self.canvas.set_wand_tolerance)
        self.slider_opacity.valueChanged.connect(self.canvas.set_mask_opacity)
        self.chk_show_mask.toggled.connect(self.canvas.set_mask_visible)
        self.combo_class.currentIndexChanged.connect(self.on_class_changed)

    # ==========================================
    # KEYBOARD SHORTCUTS
    # ==========================================

    def setup_shortcuts(self):
        shortcuts = [
            ("S", lambda: self.set_mode(MODE_SAM)),
            ("1", lambda: self.set_mode(MODE_SAM)),
            ("B", lambda: self.set_mode(MODE_BRUSH)),
            ("2", lambda: self.set_mode(MODE_BRUSH)),
            ("E", lambda: self.set_mode(MODE_ERASER)),
            ("3", lambda: self.set_mode(MODE_ERASER)),
            ("L", lambda: self.set_mode(MODE_LASSO)),
            ("4", lambda: self.set_mode(MODE_LASSO)),
            ("W", lambda: self.set_mode(MODE_WAND)),
            ("5", lambda: self.set_mode(MODE_WAND)),
            ("P", lambda: self.set_mode(MODE_POLYGON)),
            ("6", lambda: self.set_mode(MODE_POLYGON)),

            ("G", lambda: self.combo_class.setCurrentIndex(0)),
            ("D", lambda: self.combo_class.setCurrentIndex(1)),
            ("Y", lambda: self.combo_class.setCurrentIndex(2)),

            ("A", lambda: self.accept_action(1)),
            ("Space", lambda: self.accept_action(1)),
            ("Shift+A", lambda: self.accept_sam_proposal(0)),
            ("C", self.close_polygon),
            ("M", self.cycle_masks),
            ("Escape", self.cancel_pending),
            ("Backspace", self.remove_last_vertex),

            ("H", self.fill_holes),
            ("N", self.remove_noise),
            ("V", self.chk_show_mask.toggle),

            ("Ctrl+Z", self.undo),
            ("Ctrl+Y", self.redo),
            ("Ctrl+Shift+Z", self.redo),

            ("Ctrl+S", lambda: self.save_current(go_next=False)),
            ("Return", lambda: self.save_current(go_next=False)),
            ("Enter", lambda: self.save_current(go_next=False)),
            ("Shift+Return", lambda: self.save_current(go_next=True)),
            ("Shift+Enter", lambda: self.save_current(go_next=True)),

            ("Right", self.next_image),
            ("Left", self.prev_image),
            ("U", self.next_unlabeled_image),
            ("R", self.canvas.reset_zoom),
            ("Ctrl+0", self.canvas.reset_zoom),
        ]

        self.shortcuts = []

        for sequence, slot in shortcuts:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.activated.connect(slot)
            self.shortcuts.append(shortcut)

    # +/- and [ ] are read here (not with QShortcut) so they work with any
    # keyboard layout and with the numeric keypad
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Plus, Qt.Key_BracketRight):
            self.canvas.set_brush_radius(self.canvas.brush_radius + 2)

        elif event.key() in (Qt.Key_Minus, Qt.Key_BracketLeft):
            self.canvas.set_brush_radius(self.canvas.brush_radius - 2)

        else:
            super().keyPressEvent(event)

    # ==========================================
    # TOOLS AND CLASS
    # ==========================================

    def set_mode(self, mode):
        if mode == MODE_SAM and self.predictor is None:
            self.update_status("SAM 2 is not available; use the manual tools.")
            mode = MODE_BRUSH

        self.canvas.set_mode(mode)
        self.mode_buttons[mode].setChecked(True)

        self.lbl_help.setText(MODE_HELP[mode] + "\n" + COMMON_HELP)
        self.update_status()

    def on_class_changed(self):
        cls = self.combo_class.currentData()
        self.editor.cls = cls

        color = CLASS_COMBO_BG.get(cls, "#2d6a4f")
        self.combo_class.setStyleSheet(f"font-weight: bold; background-color: {color};")

        self.canvas.update()
        self.update_status()

    def sync_brush_spin(self, value):
        self.spin_brush.blockSignals(True)
        self.spin_brush.setValue(value)
        self.spin_brush.blockSignals(False)
        self.update_status()

    def sync_tolerance_spin(self, value):
        self.spin_tolerance.blockSignals(True)
        self.spin_tolerance.setValue(value)
        self.spin_tolerance.blockSignals(False)
        self.update_status()

    # ==========================================
    # OPEN FOLDER
    # ==========================================

    def select_folder(self):
        if not self.confirm_unsaved():
            return

        folder = QFileDialog.getExistingDirectory(self, "Select image folder")

        if not folder:
            return

        # Images: plant_dataset/<plant>/<visit>/ (only read). Masks and
        # progress: <mask_root>/<plant>/ - nothing is written next to the images.
        plant = os.path.basename(os.path.dirname(os.path.abspath(folder)))
        plant_root = os.path.join(self.mask_root, plant)
        auto_folder = os.path.join(plant_root, "dataset", "masks")

        if not os.path.isdir(auto_folder):
            reply = QMessageBox.question(
                self, "No 3-class masks",
                f"There are no automatic 3-class masks for '{plant}' in:\n{auto_folder}\n\n"
                f"Open the folder anyway (starting with empty masks)?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return

        self.image_folder = folder
        self.base_folder = plant_root
        self.auto_mask_folder = auto_folder

        # One output tree per annotator, so that several people can label the
        # same images without overwriting each other's masks
        dataset_folder = os.path.join(self.base_folder, "dataset")
        if self.annotator:
            dataset_folder = os.path.join(dataset_folder, "annotators", self.annotator)

        self.mask_folder = os.path.join(dataset_folder, "masks")
        self.overlay_folder = os.path.join(dataset_folder, "overlays")
        os.makedirs(self.mask_folder, exist_ok=True)
        os.makedirs(self.overlay_folder, exist_ok=True)

        self.progress_manager = ProgressManager(self.base_folder, self.annotator)
        print(f"Images: {self.image_folder}\nMasks read from: {auto_folder}\nMasks saved to: {self.mask_folder}")
        self.image_files = get_image_list(self.image_folder)

        if not self.image_files:
            QMessageBox.warning(self, "Warning", "No compatible images were found.")
            return

        prog = self.progress_manager.load_progress()
        self.current_index = prog.get("current_image", 0)

        if self.current_index >= len(self.image_files):
            self.current_index = 0

        self.load_image(self.current_index)

    # ==========================================
    # LOAD IMAGE
    # ==========================================

    def mask_path_for(self, filename):
        return os.path.join(self.mask_folder, get_mask_filename(filename))

    def load_image(self, index):
        if not self.image_files or index < 0 or index >= len(self.image_files):
            return

        self.current_index = index

        filename = self.image_files[index]
        image_path = os.path.join(self.image_folder, filename)

        self.current_image_path = image_path

        image, profile = read_image(image_path)

        if image is None:
            QMessageBox.critical(self, "Error", f"Could not load:\n{image_path}")
            return

        self.current_img_array = image
        self.current_profile = profile

        self.current_masks = None
        self.current_scores = None
        self.selected_mask_idx = 0

        # The SAM embedding is computed only when SAM is used on this image
        self.sam_image_ready = False

        mask_path = self.mask_path_for(filename)
        existing = read_mask(mask_path) if os.path.exists(mask_path) else None
        source = "your saved mask" if existing is not None else None

        # With --annotator and no correction yet: start from the automatic
        # 3-class mask (read only; saving goes to annotators/NAME/)
        if existing is None and self.auto_mask_folder:
            auto_path = os.path.join(self.auto_mask_folder, get_mask_filename(filename))
            if os.path.normcase(auto_path) != os.path.normcase(mask_path) and os.path.exists(auto_path):
                existing = read_mask(auto_path)
                source = "automatic 3-class mask (not modified; saving writes your copy)"

        self.editor.reset(image, existing)
        self.canvas.set_image(image)

        if self.progress_manager:
            self.progress_manager.set_current(self.current_index)

        self.update_ui_info(os.path.exists(mask_path))

        if existing is not None and existing.shape != image.shape[:2]:
            self.update_status(
                f"WARNING: the saved mask {existing.shape} does not match "
                f"the image {image.shape[:2]}; starting with an empty mask."
            )
        else:
            self.update_status(f"Image loaded ({source})." if source else "Image loaded (no mask).")

    # ==========================================
    # UI INFO
    # ==========================================

    def update_ui_info(self, is_labeled):
        total = len(self.image_files)
        current = self.current_index + 1 if total else 0

        filename = (
            self.image_files[self.current_index]
            if self.image_files and self.current_index >= 0
            else "-"
        )

        status = "Yes ✓" if is_labeled else "No ✗"

        self.lbl_info.setText(f"Image: {current} / {total} | Labeled: {status}")
        self.lbl_file.setText(f"File: {filename}")

        completed = 0

        if self.progress_manager:
            completed = len(self.progress_manager.load_progress().get("completed", []))

        percent = int((completed / total) * 100) if total > 0 else 0

        self.progress_bar.setValue(percent)

    def has_unsaved_changes(self):
        return self.editor.dirty or self.current_masks is not None

    def update_status(self, message=None):
        parts = []

        if message:
            parts.append(message)

        mode = self.canvas.mode
        parts.append(f"Tool: {MODE_NAMES[mode]}")
        parts.append(f"Class: {CLASS_NAMES[self.editor.cls]}")

        if mode in (MODE_BRUSH, MODE_ERASER):
            parts.append(f"Radius: {self.canvas.brush_radius} px")
        elif mode == MODE_WAND:
            parts.append(f"Tolerance: {self.canvas.wand_tolerance}")

        if self.editor.mask is not None:
            parts.append(
                f"🟢 {self.editor.class_fraction(CLASS_GREEN) * 100:.2f}% "
                f"🟠 {self.editor.class_fraction(CLASS_BROWN) * 100:.2f}% "
                f"🟡 {self.editor.class_fraction(CLASS_YELLOW) * 100:.2f}%"
            )

        points, labels, box = self.canvas.get_sam_prompts()

        if points or box is not None:
            n_pos = sum(1 for label in labels if label == 1)
            n_neg = sum(1 for label in labels if label == 0)
            sam_text = f"SAM +{n_pos} / -{n_neg}"

            if box is not None:
                sam_text += " + box"

            parts.append(sam_text)

        if self.current_masks is not None and self.current_scores is not None:
            score = float(self.current_scores[self.selected_mask_idx])
            parts.append(
                f"Score: {score:.4f} | Mask: "
                f"{self.selected_mask_idx + 1}/{len(self.current_masks)}"
            )

        if self.has_unsaved_changes():
            parts.append("● Unsaved")

        self.lbl_status.setText(" | ".join(parts))

        self.setWindowTitle(("* " if self.has_unsaved_changes() else "") + self.window_title)

    def on_mask_changed(self):
        self.update_status()

    # ==========================================
    # SAM PREDICTION
    # ==========================================

    def ensure_sam_image(self):
        if self.sam_image_ready or self.predictor is None:
            return

        self.lbl_status.setText("Computing the SAM embedding of the image...")
        QApplication.processEvents()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.predictor.set_image(self.current_img_array)
            self.sam_image_ready = True
        finally:
            QApplication.restoreOverrideCursor()

    def run_prediction(self):
        if self.predictor is None or self.current_img_array is None:
            return

        points, labels, box = self.canvas.get_sam_prompts()

        if not points and box is None:
            self.current_masks = None
            self.current_scores = None
            self.canvas.set_sam_mask(None)
            self.update_status()
            return

        try:
            self.ensure_sam_image()

            masks, scores = self.predictor.predict(points, labels, box)

            if masks is not None and len(masks) > 0:
                masks, scores = self.order_by_granularity(masks, scores)
                self.current_masks = masks
                self.current_scores = scores
                self.selected_mask_idx = 0
                self.update_mask_display()
            else:
                self.update_status("SAM returned no masks.")

        except Exception as e:
            self.update_status(f"SAM error: {e}")

    def order_by_granularity(self, masks, scores):
        """
        SAM returns 3 candidates per prompt, from a sub-part up to the whole
        object. The first one shown depends on the chosen granularity; M still
        cycles through the others.
        """
        granularity = self.combo_granularity.currentData()

        if granularity == GRANULARITY_BEST:
            return masks, scores

        areas = np.array([np.count_nonzero(m) for m in masks])
        order = np.argsort(areas)

        if granularity == GRANULARITY_WHOLE:
            order = order[::-1]

        return masks[order], scores[order]

    def proposal_mask(self, idx):
        """
        Boolean mask of the SAM candidate `idx`. With the "Part" granularity
        only the connected pieces that contain a positive click are kept, so
        a click selects the shape under the cursor and not everything SAM
        considers similar in the image.
        """
        mask_bool = np.squeeze(self.current_masks[idx]).astype(bool)

        if self.combo_granularity.currentData() != GRANULARITY_PART:
            return mask_bool

        points, labels, _ = self.canvas.get_sam_prompts()
        positives = [(x, y) for (x, y), label in zip(points, labels) if label == 1]

        if not positives or not mask_bool.any():
            return mask_bool

        _, components = cv2.connectedComponents(mask_bool.astype(np.uint8), connectivity=8)

        h, w = mask_bool.shape
        keep = {
            int(components[y, x]) for x, y in positives
            if 0 <= x < w and 0 <= y < h and components[y, x] > 0
        }

        if not keep:
            return mask_bool

        return np.isin(components, list(keep))

    def update_mask_display(self):
        if self.current_masks is None or len(self.current_masks) == 0:
            return

        self.canvas.set_sam_mask(self.proposal_mask(self.selected_mask_idx))
        self.update_status()

    def cycle_masks(self):
        if self.current_masks is not None and len(self.current_masks) > 1:
            self.selected_mask_idx = (self.selected_mask_idx + 1) % len(self.current_masks)
            self.update_mask_display()

    def get_selected_sam_mask(self):
        if self.current_masks is None or self.current_img_array is None:
            return None

        idx = self.selected_mask_idx

        if idx >= len(self.current_masks):
            idx = 0

        mask_bool = self.proposal_mask(idx)

        if mask_bool.shape != self.current_img_array.shape[:2]:
            return None

        return mask_bool

    def accept_sam_proposal(self, add=1):
        mask_bool = self.get_selected_sam_mask()

        if mask_bool is None:
            self.update_status("There is no SAM proposal to apply.")
            return False

        bbox = self.editor.apply_mask(mask_bool, bool(add))

        self.clear_sam(message=None)

        if bbox is not None:
            self.canvas.refresh_overlay(bbox)

        self.update_status(
            f"SAM proposal added to the {CLASS_NAMES[self.editor.cls]} class."
            if add else
            "SAM proposal subtracted from the mask."
        )
        return True

    def clear_sam(self, message="SAM proposal cleared. The mask is kept."):
        self.canvas.clear_sam()

        self.current_masks = None
        self.current_scores = None
        self.selected_mask_idx = 0

        self.update_status(message)

    # ==========================================
    # POLYGON AND PENDING ACTIONS
    # ==========================================

    def accept_action(self, add=1):
        """A / Space: closes the polygon in progress, otherwise accepts the SAM proposal."""
        if self.canvas.has_polygon():
            self.close_polygon()
        else:
            self.accept_sam_proposal(add)

    def close_polygon(self):
        if self.canvas.has_polygon():
            self.canvas.close_polygon()

    def remove_last_vertex(self):
        if self.canvas.remove_last_polygon_vertex():
            self.update_status("Last polygon vertex removed.")

    def cancel_pending(self):
        """Esc: discards the polygon in progress and the SAM proposal."""
        cancelled = self.canvas.cancel_polygon()

        self.clear_sam(message="Polygon cancelled." if cancelled else
                       "SAM proposal cleared. The mask is kept.")

    # ==========================================
    # UNDO / REDO
    # ==========================================

    def undo(self):
        # A polygon in progress is undone vertex by vertex
        if self.canvas.has_polygon():
            self.canvas.remove_last_polygon_vertex()
            self.update_status("Last polygon vertex removed.")
            return

        # In SAM mode the prompts are undone first
        if self.canvas.mode == MODE_SAM and self.canvas.has_sam_prompts():
            self.canvas.remove_last_prompt()
            self.run_prediction()
            return

        if self.editor.undo():
            self.canvas.refresh_overlay()
            self.update_status("Undone.")
        else:
            self.update_status("Nothing to undo.")

    def redo(self):
        if self.editor.redo():
            self.canvas.refresh_overlay()
            self.update_status("Redone.")
        else:
            self.update_status("Nothing to redo.")

    # ==========================================
    # MASK CLEANUP
    # ==========================================

    def fill_holes(self):
        if self.editor.mask is None:
            return

        n = self.editor.fill_small_holes(self.spin_clean_area.value())

        if n:
            self.canvas.refresh_overlay()

        self.update_status(f"Holes filled: {n}.")

    def remove_noise(self):
        if self.editor.mask is None:
            return

        n = self.editor.remove_small_components(self.spin_clean_area.value())

        if n:
            self.canvas.refresh_overlay()

        self.update_status(f"Specks removed: {n}.")

    def clear_all_labels(self):
        if not self.editor.has_labels():
            return

        reply = QMessageBox.question(
            self,
            "Clear labels",
            "Clear all the labels of this image?\n"
            "(It can be undone with Ctrl+Z until you change image)",
            QMessageBox.Yes | QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        self.editor.clear()
        self.canvas.refresh_overlay()
        self.update_status("Labels cleared.")

    # ==========================================
    # NAVIGATION
    # ==========================================

    def confirm_unsaved(self):
        """True when it is safe to continue (saved, discarded or no changes)."""
        if self.current_img_array is None or not self.has_unsaved_changes():
            return True

        if self.chk_autosave.isChecked():
            return self.save_current(go_next=False, ask=False)

        reply = QMessageBox.question(
            self,
            "Unsaved changes",
            "There are unsaved changes in this image.\nDo you want to save them?",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            QMessageBox.Yes
        )

        if reply == QMessageBox.Cancel:
            return False

        if reply == QMessageBox.Yes:
            return self.save_current(go_next=False, ask=False)

        return True

    def next_image(self):
        if not self.image_files:
            return

        if self.current_index >= len(self.image_files) - 1:
            QMessageBox.information(self, "End", "You have reached the last image.")
            return

        if self.confirm_unsaved():
            self.load_image(self.current_index + 1)

    def prev_image(self):
        if self.current_index > 0 and self.confirm_unsaved():
            self.load_image(self.current_index - 1)

    def next_unlabeled_image(self):
        if not self.image_files:
            return

        for index in range(self.current_index + 1, len(self.image_files)):
            if not os.path.exists(self.mask_path_for(self.image_files[index])):
                if self.confirm_unsaved():
                    self.load_image(index)
                return

        QMessageBox.information(self, "End", "There are no unlabeled images after this one.")

    # ==========================================
    # SAVE
    # ==========================================

    def save_current(self, go_next=False, ask=True):
        if not self.image_files or self.current_index < 0 or self.current_img_array is None:
            return False

        # A pending SAM proposal is included when saving
        if self.current_masks is not None:
            self.accept_sam_proposal(1)

        filename = self.image_files[self.current_index]
        mask_path = self.mask_path_for(filename)

        combined_mask = self.editor.mask.copy()

        # Empty mask
        if ask and not combined_mask.any():
            reply = QMessageBox.question(
                self,
                "Empty mask",
                "There are no labeled regions. Do you want to save an empty mask?",
                QMessageBox.Yes | QMessageBox.No
            )

            if reply == QMessageBox.No:
                return False

        # Save mask and overlay
        try:
            save_mask(combined_mask, mask_path, self.current_profile)

            save_overlay(
                self.current_img_array,
                combined_mask,
                os.path.join(self.overlay_folder, get_overlay_filename(filename))
            )

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save:\n{e}")
            return False

        self.editor.dirty = False

        # Progress
        self.progress_manager.mark_completed(filename, self.current_index, True)

        self.update_ui_info(True)
        self.update_status(f"Saved: {mask_path}")

        if go_next:
            self.next_image()

        return True

    # ==========================================
    # DELETE IMAGE
    # ==========================================

    def delete_current_image(self):
        QMessageBox.information(self, "Disabled", "Deleting images is disabled in the 3-class labeler.")
        return

        if not self.image_files or self.current_index < 0:
            QMessageBox.warning(self, "Warning", "No image is loaded.")
            return

        filename = self.image_files[self.current_index]

        image_path = os.path.join(self.image_folder, filename)
        mask_path = self.mask_path_for(filename)
        overlay_path = os.path.join(self.overlay_folder, get_overlay_filename(filename))
        aux_path = mask_path + ".aux.xml"
        xml_path = os.path.join(self.image_folder, os.path.splitext(filename)[0] + ".xml")

        confirm = (
            f"Delete the image and its related files?\n\n"
            f"Image: {image_path}\n"
            f"Mask: {mask_path}\n"
            f"Overlay: {overlay_path}\n"
            f"AUX: {aux_path}\n"
            f"XML: {xml_path}\n\n"
            f"This action cannot be undone."
        )

        reply = QMessageBox.warning(
            self, "Confirm deletion", confirm,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )

        if reply != QMessageBox.Yes:
            return

        try:
            for path in (image_path, mask_path, overlay_path, aux_path, xml_path):
                if os.path.exists(path):
                    os.remove(path)

        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred:\n{e}")
            return

        if self.progress_manager:
            self.progress_manager.mark_completed(filename, self.current_index, False)

        # The changes of the deleted image no longer matter
        self.editor.dirty = False
        self.current_masks = None

        self.image_files.pop(self.current_index)

        if not self.image_files:
            QMessageBox.information(self, "Warning", "All the images were deleted.")

            self.current_img_array = None
            self.editor.reset(None)
            self.canvas.set_image(None)
            self.current_index = -1
            self.update_ui_info(False)
            return

        if self.current_index >= len(self.image_files):
            self.current_index = len(self.image_files) - 1

        self.load_image(self.current_index)

    # ==========================================
    # CLOSE
    # ==========================================

    def closeEvent(self, event):
        if self.confirm_unsaved():
            event.accept()
        else:
            event.ignore()


# ==========================================
# 8. ENTRY POINT
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="SAM 2 + manual labeler for cacao seedlings (3 classes)")
    parser.add_argument(
        "--annotator", type=str, default=None,
        help="annotator name: masks go to dataset/annotators/<name>/ so several "
             "people can label the same images without overwriting each other"
    )
    parser.add_argument(
        "--masks", type=str, default=DEFAULT_MASK_ROOT,
        help="root of the 3-class mask tree (<root>/<plant>/dataset/masks)"
    )
    args, qt_args = parser.parse_known_args()

    if not args.annotator:
        print("NOTE: without --annotator, saving OVERWRITES the automatic masks in "
              f"{args.masks}. Use --annotator NAME to keep them.")

    if args.annotator and not re.fullmatch(r"[A-Za-z0-9_-]+", args.annotator):
        parser.error("--annotator only accepts letters, digits, '_' and '-'")

    app = QApplication([sys.argv[0]] + qt_args)

    app.setStyleSheet("""
        QWidget {
            background-color: #2b2b2b;
            color: #e0e0e0;
        }

        QPushButton {
            background-color: #3c3f41;
            border: 1px solid #5a5e61;
            padding: 5px;
            border-radius: 3px;
        }

        QPushButton:hover {
            background-color: #4c5052;
        }

        QPushButton:checked {
            background-color: #2d6a4f;
            border: 1px solid #52b788;
        }

        QPushButton:disabled {
            color: #777777;
        }

        QSpinBox, QComboBox {
            background-color: #3c3f41;
            border: 1px solid #5a5e61;
            padding: 2px;
        }

        QProgressBar {
            background-color: #3c3f41;
        }

        QLabel {
            color: #e0e0e0;
        }
    """)

    window = MainWindow(annotator=args.annotator, mask_root=os.path.abspath(args.masks))
    window.show()

    sys.exit(app.exec())
