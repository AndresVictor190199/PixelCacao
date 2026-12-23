"""
paths.py
========
SINGLE source of truth for where every file of the framework lives.

Why it exists: up to the seventh round every script built its paths by
hand (`OUTPUTS / f"{plant}_{visit}_{suffix}{index}_px.npy"`), with the
mask method embedded as a SUFFIX in the file name. With three methods
(spectral / exg / sam2) that left 432 loose files in a single folder and
forced the suffix logic to be repeated in six different scripts. Any
change of structure had to be made six times.

Now the method is a FOLDER, not a suffix, and all three have the SAME
internal structure -- comparing two methods means comparing two identical
folders:

    pipeline/outputs/
        cubes/                  plant_XX_visit_cube.npy  (24, ~3.5 GB)
                                shared: the reflectance cube does NOT
                                depend on the mask method
        spectral/               \
            pixels/             |  a complete set of results
            maps/               |  for each mask method,
            tables/             |  with identical structure
            figures/            |
        exg/                    |
        sam2/                   /
        segmentation/           comparison BETWEEN methods (belongs to
            masks/              none of them): npz masks, evaluation,
            tables/             comparison figures
            figures/
        diagnostics/            outputs of test_full_diagnostic.py

Typical use from any script:

    paths = _import(BASE / "paths.py", "paths")     # or: import paths
    cube = np.load(paths.cube("plant_01", "2026-07-06"))
    np.save(paths.px("plant_01", "2026-07-06", "GNDVI", "exg"), data)
    fig.savefig(paths.figures("exg") / "est_power.png")

Every function that returns a FOLDER creates it if it does not exist, so
no loose mkdir is needed in each script.
"""

from pathlib import Path

BASE = Path(__file__).parent          # pipeline/
ROOT = BASE.parent                    # repository root

# --- input (not in this repository: see docs/DATA_MANIFEST.md) ---
DATA = ROOT / "data"                  # data/plant_XX/visit_YYYY-MM-DD/
RAW_DATA = ROOT / "raw_data"          # original copies of the SD card
MODELS = ROOT / "models"              # SAM2 checkpoints
DELIVERABLES = ROOT / "deliverables"  # html/pdf reports

# --- 3-class RGB classifier (hsv_hgb_v2_classifier/, self-contained) ---
# Scripts 24-26 READ its photos, masks and colour model; nothing here writes
# inside that folder. Its photos are the same 32 RGB JPGs as data/.
CLASSIFIER = ROOT / "hsv_hgb_v2_classifier"
CLASSIFIER_PHOTOS = CLASSIFIER / "plant_dataset"          # plant_XX/visit_YYYY-MM-DD/*.JPG
CLASSIFIER_CORRECTIONS = CLASSIFIER / "masks_3class"      # the annotator's corrected masks (15)
CLASSIFIER_MASKS = CLASSIFIER / "outputs" / "masks"       # 3-class masks of all 32 photos
CLASSIFIER_COLOR_MODEL = CLASSIFIER / "models" / "hsv_hgb_v2_color_classifier.joblib"
CLASSIFIER_ANNOTATOR = "Gissel"
CLASSIFIER_GRID = CLASSIFIER / "grid_points"              # blind grid-point labels (grid_point_labeler.py)
RATING_RETURNS = CLASSIFIER_GRID / "returns"             # private answers_<name>_<session>.zip files

# --- output ---
OUTPUTS = BASE / "outputs"
CUBES = OUTPUTS / "cubes"

METHODS = ("spectral", "exg", "sam2")

# Default mask method of THIS experiment. ExG won the comparison of
# script 12: ~0 % tarp included against 11.2 % for the spectral mask and
# 3.8 % for SAM2 (see CLAUDE.md, fifth and seventh rounds).
DEFAULT_METHOD = "exg"


def _create(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------
# FOLDERS
# --------------------------------------------------------------------------

def cubes():
    """Pseudo-reflectance cubes, shared by the three methods."""
    return _create(CUBES)


def method(m=DEFAULT_METHOD):
    """Root of the results of one mask method."""
    if m not in METHODS:
        raise ValueError(f"unknown method: {m!r}. Valid: {METHODS}")
    return _create(OUTPUTS / m)


def pixels(m=DEFAULT_METHOD):
    """<method>/pixels/ -- the _px.npy of each capture and index."""
    return _create(method(m) / "pixels")


def maps(m=DEFAULT_METHOD):
    """<method>/maps/ -- one QA PNG per capture and index."""
    return _create(method(m) / "maps")


def tables(m=DEFAULT_METHOD):
    """<method>/tables/ -- index and statistics CSVs."""
    return _create(method(m) / "tables")


def figures(m=DEFAULT_METHOD):
    """<method>/figures/ -- series, heatmaps, boxplots, est_*, met_*."""
    return _create(method(m) / "figures")


def segmentation(sub=None, method=None):
    """
    outputs/segmentation/ -- what COMPARES methods with each other.

    `sub` accepts "masks", "tables" or "figures".

    `method` (13th round) subdivides the FIGURES by segmenter, because there
    are two families of plates that look alike but are not:
        figures/exg/    what the method of this experiment produces
        figures/sam2/   the same computed with SAM2
        figures/        (no method) the ones that COMPARE the methods with
                        each other and therefore belong to none
    Without that separation it was easy to look at a SAM2 figure believing
    it was ExG -- it already happened once with figures that went stale.
    """
    p = OUTPUTS / "segmentation"
    if sub:
        p = p / sub
        if method:
            p = p / method
    return _create(p)


def diagnostics():
    return _create(OUTPUTS / "diagnostics")


def rgb_drift(sub=None):
    """
    outputs/rgb_drift/ -- scripts 24-30 (RGB severity classifiers, colour
    drift sensitivity and MDC95, paired comparison, image checks, robustness,
    point ratings, decision-rule analysis). `sub` accepts "tables" or "figures".
    """
    p = OUTPUTS / "rgb_drift"
    if sub:
        p = p / sub
    return _create(p)


def classifier_photo(plant, visit, photo):
    """One RGB photo of the classifier dataset (`visit` as YYYY-MM-DD)."""
    return CLASSIFIER_PHOTOS / plant / f"visit_{visit}" / photo


def classifier_mask(plant, photo):
    """The 3-class mask (0 bg, 1 green, 2 brown, 3 yellow) of one photo."""
    return CLASSIFIER_MASKS / plant / "dataset" / "masks" / (Path(photo).stem + "_mask.tif")


# --------------------------------------------------------------------------
# FILES
# --------------------------------------------------------------------------

def cube(plant, visit):
    """The cube of one capture. It is the same for the three mask methods."""
    return cubes() / f"{plant}_{visit}_cube.npy"


def px(plant, visit, index, m=DEFAULT_METHOD):
    """All valid pixels of an index in one capture (1D array)."""
    return pixels(m) / f"{plant}_{visit}_{index}_px.npy"


def map_file(plant, visit, index, m=DEFAULT_METHOD):
    """QA PNG map of an index in one capture."""
    return maps(m) / f"{plant}_{visit}_{index}.png"


def mask_npz(plant, visit):
    """The 4 masks of one capture packed together (script 12)."""
    return segmentation("masks") / f"{plant}_{visit}_masks.npz"


def table(name, m=DEFAULT_METHOD):
    """A results CSV of method `m`. `name` goes without extension."""
    return tables(m) / f"{name}.csv"


def figure(name, m=DEFAULT_METHOD):
    """A results PNG of method `m`. `name` goes without extension."""
    return figures(m) / f"{name}.png"
