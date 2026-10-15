import os
import sys
import json
import re
import cv2
import numpy as np
import torch
import rasterio

# PySide6 Imports
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QPushButton, QFileDialog, QLabel,
                               QMessageBox, QProgressBar, QComboBox)
from PySide6.QtGui import QPainter, QPixmap, QImage, QPen, QColor, QMouseEvent
from PySide6.QtCore import Qt, Signal, QRectF, QPointF

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Same SAM2 checkpoint as the pipeline: <repo>/models/ (see docs/DATA_MANIFEST.md)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINT = os.path.join(REPO_ROOT, "models", "sam2.1_hiera_base_plus.pt")
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
DEVICE = "cuda"

SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.dng')

CLASS_BACKGROUND = 0
CLASS_GREEN = 1   # Good plant
CLASS_BROWN  = 2   # Bad plant

COLOR_GREEN_RGB = (0, 255, 0)
COLOR_BROWN_RGB  = (255, 140, 0)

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

# ==========================================
# 3. SAM 2 MODEL
# ==========================================
class SAM2Predictor:
    def __init__(self):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        self.predictor = None
        self.image_set = False
        self.load_model()

    def load_model(self):
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            print(f"Loading SAM 2 on {self.device}...")
            model = build_sam2(MODEL_CONFIG, CHECKPOINT, device=self.device)
            self.predictor = SAM2ImagePredictor(model)
            print("SAM 2 loaded successfully.")
        except Exception as e:
            print(f"Error loading SAM 2: {e}")
            raise

    def set_image(self, image: np.ndarray):
        if self.predictor:
            with torch.inference_mode():
                self.predictor.set_image(image)
            self.image_set = True

    def predict(self, points, labels):
        if not self.image_set or not points:
            return None, None
        
        points_array = np.array(points)
        labels_array = np.array(labels)

        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16 if self.device.type == 'cuda' else torch.float32):
            masks, scores, _ = self.predictor.predict(
                point_coords=points_array,
                point_labels=labels_array,
                multimask_output=True,
            )
        
        scores = np.array(scores)
        masks = np.array(masks)

        sorted_indices = np.argsort(scores)[::-1]
        return masks[sorted_indices], scores[sorted_indices]

# ==========================================
# 4. I/O AND PROGRESS
# ==========================================
def load_image(path: str):
    profile = None
    
    # 1. Special support for RAW digital negatives (.DNG)
    if path.lower().endswith('.dng'):
        try:
            import rawpy
            with rawpy.imread(path) as raw:
                # Develops the RAW into accurate RGB colors
                img_array = raw.postprocess() 
            return img_array, None
        except ImportError:
            print("Error: the rawpy library is missing. Run: pip install rawpy")
            return None, None
        except Exception as e:
            print(f"Error opening the DNG file: {e}")
            return None, None

    # 2. Support for multispectral TIFs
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
        # 3. Support for common JPG/PNG
        img_array = cv2.imread(path, cv2.IMREAD_COLOR)
        if img_array is None:
            return None, None
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

    if img_array.dtype != np.uint8:
        img_array = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    img_array = np.ascontiguousarray(img_array)
    return img_array, profile

def save_mask(mask_array, output_path, profile=None):
    mask_array = mask_array.astype(np.uint8)
    if profile:
        profile = profile.copy()
        profile.update(dtype=rasterio.uint8, count=1, compress='lzw')
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(mask_array, 1)
    else:
        cv2.imwrite(output_path, mask_array)

class ProgressManager:
    def __init__(self, base_folder):
        self.metadata_dir = os.path.join(base_folder, "metadata")
        self.progress_file = os.path.join(self.metadata_dir, "progress_sam.json")
        os.makedirs(self.metadata_dir, exist_ok=True)

    def load_progress(self):
        if os.path.exists(self.progress_file):
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {"current_image": 0, "completed": []}

    def save_progress(self, current_index, completed_list):
        with open(self.progress_file, 'w') as f:
            json.dump({"current_image": current_index, "completed": completed_list}, f, indent=4)

# ==========================================
# 5. CANVAS
# ==========================================
class ImageCanvas(QWidget):
    point_added = Signal(int, int, int, int)  # x, y, label(1/0/-1), class_id

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self.setMouseTracking(True)

        self.original_image = None
        self.display_pixmap = None
        self.target_rect = QRectF()

        # Masks being edited (the ones SAM is predicting now)
        self.class_data = {
            CLASS_GREEN: {'points': [], 'mask': None},
            CLASS_BROWN:  {'points': [], 'mask': None}
        }
        # Confirmed masks (already saved, NOT modified when adding new points)
        self.confirmed_masks = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.current_class = CLASS_GREEN

        # --- Zoom and Pan ---
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self.is_panning = False
        self.pan_start_pos = QPointF()
        self.pan_start_offset = QPointF()

    def set_current_class(self, cls):
        self.current_class = cls
        self.update()

    def set_image(self, image: np.ndarray):
        self.original_image = image
        for cls in self.class_data:
            self.class_data[cls]['points'] = []
            self.class_data[cls]['mask'] = None
        # Also reset the confirmed ones when changing image
        self.confirmed_masks = {CLASS_GREEN: None, CLASS_BROWN: None}

        # Reset zoom and pan when loading a new image
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)

        if image is None:
            self.display_pixmap = None
        else:
            h, w, ch = image.shape
            bytes_per_line = ch * w
            q_img = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.display_pixmap = QPixmap.fromImage(q_img).copy()
        self.update()

    def set_class_mask(self, cls, mask):
        self.class_data[cls]['mask'] = mask
        self.update()

    def set_confirmed_mask(self, cls, mask):
        self.confirmed_masks[cls] = mask
        self.update()

    def clear_confirmed(self):
        """Clears all the confirmed masks."""
        self.confirmed_masks = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.update()

    def get_current_points(self):
        pts = self.class_data[self.current_class]['points']
        return [(p[0], p[1]) for p in pts], [p[2] for p in pts]

    def clear_all(self):
        for cls in self.class_data:
            self.class_data[cls]['points'] = []
            self.class_data[cls]['mask'] = None
        self.update()

    def clear_class(self, cls):
        self.class_data[cls]['points'] = []
        self.class_data[cls]['mask'] = None
        self.update()

    def remove_last_point(self):
        pts = self.class_data[self.current_class]['points']
        if pts:
            pts.pop()
            return True
        return False

    # --- Geometry calculation with zoom and pan ---
    def get_display_geometry(self):
        """Computes the target_rect and the total scale considering zoom and pan."""
        if self.display_pixmap is None or self.original_image is None:
            return None, 1.0

        pm_size = self.display_pixmap.size()
        widget_size = self.size()
        base_scaled = pm_size.scaled(widget_size, Qt.KeepAspectRatio)
        if pm_size.width() == 0:
            return None, 1.0
        base_scale = base_scaled.width() / float(pm_size.width())

        total_scale = base_scale * self.zoom_factor
        orig_h, orig_w = self.original_image.shape[:2]
        display_w = orig_w * total_scale
        display_h = orig_h * total_scale

        target_rect = QRectF(self.pan_offset.x(), self.pan_offset.y(), display_w, display_h)
        return target_rect, total_scale

    def reset_view(self):
        """Resets zoom and pan to the initial position."""
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        if self.display_pixmap is None:
            return

        target_rect, total_scale = self.get_display_geometry()
        if target_rect is None:
            return

        self.target_rect = target_rect
        painter.drawPixmap(self.target_rect.toRect(), self.display_pixmap)

        if self.original_image is None:
            return

        scale_factor = total_scale

        # 1. Draw CONFIRMED masks (more opaque layer, below)
        for cls, mask in self.confirmed_masks.items():
            if mask is None:
                continue
            mask_bool = np.squeeze(mask).astype(bool)
            if mask_bool.ndim != 2:
                continue
            h, w = mask_bool.shape
            if cls == CLASS_GREEN:
                rgba_color = (0, 200, 0, 140)
            else:
                rgba_color = (200, 100, 0, 140)

            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[mask_bool] = list(rgba_color)
            q_mask = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
            mask_pixmap = QPixmap.fromImage(q_mask)
            painter.drawPixmap(self.target_rect.toRect(), mask_pixmap)

        # 2. Draw masks BEING EDITED (more transparent layer, on top)
        for cls, data in self.class_data.items():
            if data['mask'] is None:
                continue
            mask_bool = np.squeeze(data['mask']).astype(bool)
            if mask_bool.ndim != 2:
                continue
            h, w = mask_bool.shape
            if cls == CLASS_GREEN:
                rgba_color = (0, 255, 0, 80)
            else:
                rgba_color = (255, 140, 0, 80)

            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[mask_bool] = list(rgba_color)
            q_mask = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
            mask_pixmap = QPixmap.fromImage(q_mask)
            painter.drawPixmap(self.target_rect.toRect(), mask_pixmap)

        # 3. Draw points
        for cls, data in self.class_data.items():
            for p in data['points']:
                x, y, label = p
                screen_x = self.target_rect.x() + (x * scale_factor)
                screen_y = self.target_rect.y() + (y * scale_factor)

                if label == 1:
                    color = QColor(0, 255, 0) if cls == CLASS_GREEN else QColor(255, 140, 0)
                else:
                    color = Qt.red

                painter.setPen(QPen(color, 2))
                painter.setBrush(QColor(color))
                radius = 6
                painter.drawEllipse(int(screen_x - radius), int(screen_y - radius), radius * 2, radius * 2)

    # --- Mouse events: zoom, pan, clicks ---
    def wheelEvent(self, event):
        if self.display_pixmap is None or self.original_image is None:
            return

        target_rect, old_total_scale = self.get_display_geometry()
        if target_rect is None:
            return

        delta = event.angleDelta().y()
        if delta > 0:
            factor = 1.15
        else:
            factor = 1 / 1.15

        new_zoom = self.zoom_factor * factor
        # Limit zoom between 0.1x and 50x
        new_zoom = max(0.1, min(new_zoom, 50.0))
        if new_zoom == self.zoom_factor:
            return

        cursor_pos = event.position()

        # Map the cursor position to original image coordinates
        if old_total_scale > 0:
            img_x = (cursor_pos.x() - self.pan_offset.x()) / old_total_scale
            img_y = (cursor_pos.y() - self.pan_offset.y()) / old_total_scale
        else:
            return

        self.zoom_factor = new_zoom

        # Recompute the new total scale
        _, new_total_scale = self.get_display_geometry()

        # Adjust pan_offset so that the image point under the cursor stays fixed
        self.pan_offset.setX(cursor_pos.x() - img_x * new_total_scale)
        self.pan_offset.setY(cursor_pos.y() - img_y * new_total_scale)

        self.update()

    def mousePressEvent(self, event: QMouseEvent):
        if self.original_image is None or self.display_pixmap is None:
            return

        # Pan with the middle button (wheel as a button)
        if event.button() == Qt.MiddleButton:
            self.is_panning = True
            self.pan_start_pos = event.position()
            self.pan_start_offset = QPointF(self.pan_offset)
            self.setCursor(Qt.ClosedHandCursor)
            return

        # Detect Shift + left click => delete confirmed region (label = -1)
        if event.button() == Qt.LeftButton and (event.modifiers() & Qt.ShiftModifier):
            label = -1
        elif event.button() == Qt.LeftButton:
            label = 1
        elif event.button() == Qt.RightButton:
            label = 0
        else:
            return

        # Recompute the current geometry (in case there was zoom/pan since the last paint)
        target_rect, total_scale = self.get_display_geometry()
        if target_rect is None:
            return
        self.target_rect = target_rect

        screen_x = event.position().x()
        screen_y = event.position().y()

        if self.target_rect.contains(screen_x, screen_y):
            orig_x = (screen_x - self.target_rect.x()) / total_scale
            orig_y = (screen_y - self.target_rect.y()) / total_scale

            if 0 <= orig_x < self.original_image.shape[1] and 0 <= orig_y < self.original_image.shape[0]:
                if label == -1:
                    # Shift+Click: do NOT add a point, only emit the delete signal
                    self.point_added.emit(int(orig_x), int(orig_y), label, self.current_class)
                else:
                    self.class_data[self.current_class]['points'].append((int(orig_x), int(orig_y), label))
                    self.point_added.emit(int(orig_x), int(orig_y), label, self.current_class)
                self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        if self.is_panning:
            delta = event.position() - self.pan_start_pos
            self.pan_offset = self.pan_start_offset + delta
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MiddleButton and self.is_panning:
            self.is_panning = False
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        # Middle double click resets zoom/pan
        if event.button() == Qt.MiddleButton:
            self.reset_view()

# ==========================================
# 6. MAIN WINDOW
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM 2 - Severity Labeler (Cacao)")
        self.resize(1200, 800)

        try:
            self.predictor = SAM2Predictor()
        except Exception as e:
            print(f"Could not start the application: {e}")
            sys.exit(1)

        self.image_folder = None
        self.base_folder = None
        self.mask_folder = None
        self.overlay_folder = None
        self.image_files = []
        self.current_index = -1
        self.current_image_path = None
        self.current_profile = None
        self.current_img_array = None

        self.class_masks = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.class_scores = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.class_selected_idx = {CLASS_GREEN: 0, CLASS_BROWN: 0}

        # Already saved/confirmed masks (not modified when adding new points)
        self.confirmed_masks = {CLASS_GREEN: None, CLASS_BROWN: None}

        self.current_class = CLASS_GREEN
        self.progress_manager = None

        self.setup_ui()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # ---- Top toolbar ----
        toolbar = QHBoxLayout()
        self.btn_open = QPushButton("Open folder")
        self.btn_save = QPushButton("Save")
        self.btn_save_next = QPushButton("Save and next")
        self.btn_undo = QPushButton("Undo")
        self.btn_clear_class = QPushButton("Clear class")
        self.btn_clear_all = QPushButton("Clear all")
        self.btn_next_mask = QPushButton("Next Mask")
        self.btn_prev = QPushButton("Previous")
        self.btn_next = QPushButton("Next")
        self.btn_delete = QPushButton("Delete image")
        self.btn_delete.setStyleSheet("background-color: #ffcccc; color: #800000;")

        self.lbl_class = QLabel("Class:")
        self.combo_class = QComboBox()
        self.combo_class.addItem("1: Good Plant (Green)", CLASS_GREEN)
        self.combo_class.addItem("2: Bad Plant (Brown)", CLASS_BROWN)
        self.combo_class.setStyleSheet("font-weight: bold; background-color: lightgreen;")

        toolbar.addWidget(self.btn_open)
        toolbar.addWidget(self.btn_save)
        toolbar.addWidget(self.btn_save_next)
        toolbar.addWidget(self.btn_undo)
        toolbar.addWidget(self.btn_clear_class)
        toolbar.addWidget(self.btn_clear_all)
        toolbar.addWidget(self.btn_next_mask)
        toolbar.addWidget(self.btn_prev)
        toolbar.addWidget(self.btn_next)
        toolbar.addWidget(self.btn_delete)
        toolbar.addStretch()
        toolbar.addWidget(self.lbl_class)
        toolbar.addWidget(self.combo_class)
        layout.addLayout(toolbar)

        # ---- Canvas ----
        self.canvas = ImageCanvas()
        self.canvas.point_added.connect(self.on_point_added)
        layout.addWidget(self.canvas, 1)

        # ---- Bottom bar ----
        bottom = QHBoxLayout()
        self.lbl_info = QLabel("Image: - / - | Labeled: -")
        self.lbl_file = QLabel("File: None")
        self.lbl_status = QLabel("Ready. Open a folder to start.")
        self.lbl_help = QLabel(
            "🟢/🟠 Left click: positive | 🔴 Right click: negative | "
            "Shift+Left click: delete label | "
            "Wheel: zoom | Middle click+drag: pan | Middle double click: reset zoom | "
            "M: next mask | Ctrl+Z: undo | ←/→: navigate | Esc: clear all"
        )
        self.lbl_help.setStyleSheet("color: gray;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)
        bottom.addWidget(self.lbl_info)
        bottom.addWidget(self.lbl_file)
        bottom.addStretch()
        bottom.addWidget(self.lbl_status)
        bottom.addWidget(self.progress_bar)
        layout.addLayout(bottom)
        layout.addWidget(self.lbl_help)

        # Connections
        self.btn_open.clicked.connect(self.select_folder)
        self.btn_save.clicked.connect(lambda: self.save_current(go_next=False))
        self.btn_save_next.clicked.connect(lambda: self.save_current(go_next=True))
        self.btn_undo.clicked.connect(self.undo_point)
        self.btn_clear_class.clicked.connect(self.clear_current_class)
        self.btn_clear_all.clicked.connect(self.clear_all)
        self.btn_next_mask.clicked.connect(self.cycle_masks)
        self.btn_prev.clicked.connect(self.prev_image)
        self.btn_next.clicked.connect(self.next_image)
        self.btn_delete.clicked.connect(self.delete_current_image)
        self.combo_class.currentIndexChanged.connect(self.on_class_changed)

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select image folder")
        if not folder:
            return

        self.image_folder = folder
        self.base_folder = os.path.dirname(folder)
        self.mask_folder = os.path.join(self.base_folder, "dataset", "masks")
        self.overlay_folder = os.path.join(self.base_folder, "dataset", "overlays")
        os.makedirs(self.mask_folder, exist_ok=True)
        os.makedirs(self.overlay_folder, exist_ok=True)

        self.progress_manager = ProgressManager(self.base_folder)
        self.image_files = get_image_list(self.image_folder)

        if not self.image_files:
            QMessageBox.warning(self, "Warning", "No compatible images were found.")
            return

        prog = self.progress_manager.load_progress()
        self.current_index = prog.get("current_image", 0)
        if self.current_index >= len(self.image_files):
            self.current_index = 0

        self.load_image(self.current_index)

    def load_image(self, index):
        if not self.image_files or index < 0 or index >= len(self.image_files):
            return

        self.current_index = index
        filename = self.image_files[index]
        image_path = os.path.join(self.image_folder, filename)
        self.current_image_path = image_path

        image, profile = load_image(image_path)
        if image is None:
            QMessageBox.critical(self, "Error", f"Could not load:\n{image_path}")
            return

        self.current_img_array = image
        self.current_profile = profile

        # Reset editing state and confirmed ones
        self.class_masks = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.class_scores = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.class_selected_idx = {CLASS_GREEN: 0, CLASS_BROWN: 0}
        self.confirmed_masks = {CLASS_GREEN: None, CLASS_BROWN: None}

        self.canvas.set_image(image)
        self.predictor.set_image(image)

        mask_path = os.path.join(self.mask_folder, get_mask_filename(filename))
        is_labeled = False
        if os.path.exists(mask_path):
            is_labeled = True
            existing = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if existing is not None:
                # Already saved masks are loaded as CONFIRMED (they are not edited)
                for cls in [CLASS_GREEN, CLASS_BROWN]:
                    bool_mask = (existing == cls)
                    if bool_mask.any():
                        self.confirmed_masks[cls] = bool_mask
                        self.canvas.set_confirmed_mask(cls, bool_mask)

        self.update_ui_info(is_labeled)
        self.lbl_status.setText("Image loaded. Left click (positive) or right click (negative).")

    def update_ui_info(self, is_labeled):
        total = len(self.image_files)
        current = self.current_index + 1 if total else 0
        filename = self.image_files[self.current_index] if self.image_files else "-"
        status = "Yes ✓" if is_labeled else "No ✗"
        self.lbl_info.setText(f"Image: {current} / {total} | Labeled: {status}")
        self.lbl_file.setText(f"File: {filename}")

        completed = 0
        if self.progress_manager:
            completed = len(self.progress_manager.load_progress().get("completed", []))
        percent = int((completed / total) * 100) if total > 0 else 0
        self.progress_bar.setValue(percent)

    def on_class_changed(self):
        new_class = self.combo_class.currentData()
        self.current_class = new_class
        self.canvas.set_current_class(new_class)
        if new_class == CLASS_GREEN:
            self.combo_class.setStyleSheet("font-weight: bold; background-color: lightgreen;")
        else:
            self.combo_class.setStyleSheet("font-weight: bold; background-color: lightcoral;")
        self.update_status()

    def on_point_added(self, x, y, label, cls):
        if label == -1:
            # Shift+Click: delete confirmed region of the current class
            self.delete_confirmed_region(x, y, cls)
        else:
            self.run_prediction(cls)

    def delete_confirmed_region(self, x, y, cls):
        """Deletes the connected confirmed region where the click was made, only of the current class."""
        confirmed = self.confirmed_masks.get(cls)
        if confirmed is None:
            self.lbl_status.setText(f"There are no confirmed labels of the {'Green' if cls == CLASS_GREEN else 'Brown'} class.")
            return

        h, w = confirmed.shape
        if not (0 <= x < w and 0 <= y < h):
            return

        if not confirmed[y, x]:
            self.lbl_status.setText(
                f"The click did not fall on a confirmed label of the "
                f"{'Green' if cls == CLASS_GREEN else 'Brown'} class."
            )
            return

        # Identify the connected component that contains the clicked point
        mask_uint8 = confirmed.astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(mask_uint8, connectivity=8)

        if num_labels <= 1:
            return

        target_label = labels[y, x]
        if target_label == 0:
            return

        # Create a new mask without that connected component
        new_mask = confirmed.copy()
        new_mask[labels == target_label] = False

        if not new_mask.any():
            new_mask = None

        self.confirmed_masks[cls] = new_mask
        self.canvas.set_confirmed_mask(cls, new_mask)
        self.update_status()
        self.lbl_status.setText(
            f"Label deleted from the {'Green' if cls == CLASS_GREEN else 'Brown'} class. "
            f"Remember to Save to persist the change."
        )

    def run_prediction(self, cls):
        points, labels = self.canvas.get_current_points()
        if not points:
            self.class_masks[cls] = None
            self.class_scores[cls] = None
            self.canvas.set_class_mask(cls, None)
            self.update_status()
            return

        try:
            masks, scores = self.predictor.predict(points, labels)
            if masks is not None and len(masks) > 0:
                self.class_masks[cls] = masks
                self.class_scores[cls] = scores
                self.class_selected_idx[cls] = 0
                self.update_class_mask_display(cls)
            else:
                self.lbl_status.setText("SAM returned no masks.")
        except Exception as e:
            self.lbl_status.setText(f"SAM error: {str(e)}")

    def update_class_mask_display(self, cls):
        masks = self.class_masks[cls]
        if masks is None or len(masks) == 0:
            return
        idx = self.class_selected_idx[cls]
        if idx >= len(masks):
            idx = 0
        mask = masks[idx]
        self.canvas.set_class_mask(cls, mask)
        self.update_status()

    def cycle_masks(self):
        cls = self.current_class
        masks = self.class_masks.get(cls)
        if masks is not None and len(masks) > 1:
            self.class_selected_idx[cls] = (self.class_selected_idx[cls] + 1) % len(masks)
            self.update_class_mask_display(cls)

    def update_status(self):
        cls = self.current_class
        masks = self.class_masks.get(cls)
        scores = self.class_scores.get(cls)
        idx = self.class_selected_idx.get(cls, 0)

        n_green = len(self.canvas.class_data[CLASS_GREEN]['points'])
        n_brown = len(self.canvas.class_data[CLASS_BROWN]['points'])
        cls_name = "Green" if cls == CLASS_GREEN else "Brown"

        # Count confirmed regions
        conf_green = "Yes" if self.confirmed_masks[CLASS_GREEN] is not None else "No"
        conf_brown = "Yes" if self.confirmed_masks[CLASS_BROWN] is not None else "No"

        zoom = self.canvas.zoom_factor

        if masks is not None and scores is not None and len(masks) > 0:
            score = float(scores[idx])
            self.lbl_status.setText(
                f"🟢 Green pts: {n_green} (conf: {conf_green}) | 🟠 Brown pts: {n_brown} (conf: {conf_brown}) | "
                f"Class: {cls_name} | Score: {score:.4f} | Mask: {idx+1}/{len(masks)} | Zoom: {zoom:.2f}x"
            )
        else:
            self.lbl_status.setText(
                f"🟢 Green pts: {n_green} (conf: {conf_green}) | 🟠 Brown pts: {n_brown} (conf: {conf_brown}) | "
                f"Class: {cls_name} | Zoom: {zoom:.2f}x"
            )

    def undo_point(self):
        if self.canvas.remove_last_point():
            points, _ = self.canvas.get_current_points()
            if points:
                self.run_prediction(self.current_class)
            else:
                self.class_masks[self.current_class] = None
                self.class_scores[self.current_class] = None
                self.canvas.set_class_mask(self.current_class, None)
                self.update_status()

    def clear_current_class(self):
        # Only clears the EDITING of the current class, does NOT touch the confirmed ones
        self.canvas.clear_class(self.current_class)
        self.class_masks[self.current_class] = None
        self.class_scores[self.current_class] = None
        self.update_status()
        self.lbl_status.setText(f"Class editing cleared. The confirmed labels are kept.")

    def clear_all(self):
        # Clears EDITING + CONFIRMED of both classes
        self.canvas.clear_all()
        self.canvas.clear_confirmed()
        self.class_masks = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.class_scores = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.confirmed_masks = {CLASS_GREEN: None, CLASS_BROWN: None}
        self.update_status()
        self.lbl_status.setText("All cleared: editing and confirmed labels deleted (not saved to disk yet).")

    def next_image(self):
        if self.image_files and self.current_index < len(self.image_files) - 1:
            self.load_image(self.current_index + 1)
        else:
            QMessageBox.information(self, "End", "You have reached the last image.")

    def prev_image(self):
        if self.current_index > 0:
            self.load_image(self.current_index - 1)

    def save_current(self, go_next=False):
        if not self.image_files or self.current_index < 0:
            return

        filename = self.image_files[self.current_index]
        mask_file = get_mask_filename(filename)
        mask_path = os.path.join(self.mask_folder, mask_file)

        if self.current_img_array is None:
            return

        h, w = self.current_img_array.shape[:2]
        # Start from scratch and paint first the confirmed ones + then the current editing
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        for cls in [CLASS_BROWN, CLASS_GREEN]:
            # 1. Confirmed region (already saved previously)
            confirmed = self.confirmed_masks.get(cls)
            # 2. Region currently being edited (the one SAM predicted and the user selected)
            editing = None
            mask = self.class_masks.get(cls)
            if mask is not None:
                if isinstance(mask, np.ndarray) and mask.ndim == 3:
                    idx = self.class_selected_idx.get(cls, 0)
                    if idx >= len(mask):
                        idx = 0
                    editing = np.squeeze(mask[idx]).astype(bool)
                else:
                    editing = np.squeeze(mask).astype(bool)

            # Merge confirmed + editing
            final = None
            if confirmed is not None:
                final = confirmed.copy()
                if editing is not None and editing.shape == (h, w):
                    final = final | editing
            elif editing is not None and editing.shape == (h, w):
                final = editing

            if final is not None and final.shape == (h, w):
                combined_mask[final] = cls
                # Confirm the just-saved region (freeze it)
                self.confirmed_masks[cls] = final
                self.canvas.set_confirmed_mask(cls, final)

            # Clear the editing of this class (points + mask being edited)
            self.class_masks[cls] = None
            self.class_scores[cls] = None
            self.class_selected_idx[cls] = 0
            self.canvas.clear_class(cls)

        if not combined_mask.any():
            reply = QMessageBox.question(
                self, "Empty mask",
                "There are no labeled regions. Do you want to save an empty mask?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        if os.path.exists(mask_path):
            reply = QMessageBox.question(
                self, "Overwrite",
                "The mask already exists. Do you want to overwrite it?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        save_mask(combined_mask, mask_path, self.current_profile)

        overlay_file = os.path.splitext(filename)[0] + "_overlay.jpg"
        overlay_path = os.path.join(self.overlay_folder, overlay_file)
        colored = np.zeros_like(self.current_img_array)
        colored[combined_mask == CLASS_GREEN] = COLOR_GREEN_RGB
        colored[combined_mask == CLASS_BROWN]  = COLOR_BROWN_RGB
        overlay_img = cv2.addWeighted(self.current_img_array, 0.6, colored, 0.4, 0)
        overlay_bgr = cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(overlay_path, overlay_bgr)

        prog = self.progress_manager.load_progress()
        if filename not in prog["completed"]:
            prog["completed"].append(filename)
        self.progress_manager.save_progress(self.current_index, prog["completed"])

        self.update_ui_info(True)
        self.lbl_status.setText(f"Saved and confirmed: {mask_path} | You can now label another region.")

        if go_next:
            self.next_image()

    def delete_current_image(self):
        if not self.image_files or self.current_index < 0:
            QMessageBox.warning(self, "Warning", "No image is loaded.")
            return

        filename = self.image_files[self.current_index]
        image_path = os.path.join(self.image_folder, filename)
        mask_path = os.path.join(self.mask_folder, get_mask_filename(filename))
        overlay_path = os.path.join(self.overlay_folder, os.path.splitext(filename)[0] + "_overlay.jpg")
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
            self, "Confirm deletion",
            confirm, QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        try:
            if os.path.exists(image_path):  os.remove(image_path)
            if os.path.exists(mask_path):   os.remove(mask_path)
            if os.path.exists(overlay_path): os.remove(overlay_path)
            if os.path.exists(aux_path):     os.remove(aux_path)
            if os.path.exists(xml_path):     os.remove(xml_path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred:\n{e}")
            return

        if self.progress_manager:
            prog = self.progress_manager.load_progress()
            if filename in prog["completed"]:
                prog["completed"].remove(filename)
                self.progress_manager.save_progress(
                    prog.get("current_image", 0), prog["completed"]
                )

        self.image_files.pop(self.current_index)

        if not self.image_files:
            QMessageBox.information(self, "Warning", "All the images were deleted.")
            self.canvas.set_image(None)
            self.current_index = -1
            self.update_ui_info(False)
            return

        if self.current_index >= len(self.image_files):
            self.current_index = len(self.image_files) - 1

        self.load_image(self.current_index)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Right:
            self.next_image()
        elif event.key() == Qt.Key_Left:
            self.prev_image()
        elif event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            self.undo_point()
        elif event.key() == Qt.Key_M:
            self.cycle_masks()
        elif event.key() == Qt.Key_R:
            self.canvas.reset_view()
        elif event.key() == Qt.Key_Escape:
            self.clear_all()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.save_current(go_next=False)
        else:
            super().keyPressEvent(event)

# ==========================================
# 7. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet("""
        QWidget { background-color: #2b2b2b; color: #e0e0e0; }
        QPushButton { background-color: #3c3f41; border: 1px solid #5a5e61; padding: 5px; border-radius: 3px; }
        QPushButton:hover { background-color: #4c5052; }
        QStatusBar { background-color: #2b2b2b; }
        QComboBox { background-color: #3c3f41; color: #e0e0e0; padding: 3px; }
        QProgressBar { background-color: #3c3f41; }
        QLabel { color: #e0e0e0; }
    """)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())