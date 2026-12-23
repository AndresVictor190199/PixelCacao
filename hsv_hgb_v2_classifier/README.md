# hsv_hgb_v2_classifier — 3-class leaf colour labelling (v3 + SAM 2.1 + HGB v2)

Self-contained model that labels every plant pixel of the RGB photos as
**green** (healthy), **brown** (necrosis / dry tissue) or **yellow**
(chlorosis). It is independent from `pipeline/`: nothing here reads or
writes outside this folder. Scripts `pipeline/24_*` and `pipeline/25_*`
import it READ ONLY (photos, masks, colour model and helper functions)
for the drift analysis of the Plant Methods paper; they never write here.

| Class | Value | Overlay colour |
|---|---|---|
| background | 0 | — |
| green | 1 | (0, 255, 0) |
| brown | 2 | (255, 140, 0) |
| yellow | 3 | (255, 255, 0) |

## How it works

1. **Plant contour.** `leaf_autolabel_v3.py` gives a coarse plant mask.
   It uses HistGradientBoosting on colour and texture features, with
   illumination correction, hysteresis and leave-one-plant-out
   thresholds. `leaf_autolabel_sam.py` then refines that mask with
   **SAM 2.1 Hiera B+**. The image encoder stays frozen; the prompt
   encoder and mask decoder were fine-tuned on the corrected masks.
   Historical contour scores used pooled threshold tuning and training
   prompts with information from the outer tray. They cannot establish
   held-out performance. The revised trainer excludes the outer tray from
   both steps and records fold thresholds in `cv_evaluation/summary.json`.
   The archived weights and masks predate that change.
2. **Colour classifier (HGB v2).** A per-pixel HistGradientBoosting
   classifier works on the smoothed plant crop. It uses 9 features: H, S,
   V, L, a, b and normalised r, g, b. It is trained on Gissel's corrected
   3-class masks, after one refinement: pixels she painted yellow but
   whose **Lab chroma is below 40** are relabelled brown. Those are dull,
   pale or dark dry tissue; real chlorosis has chroma ~52. The prior
   correction is attenuated (exponent 0.7).
3. **Small-lesion rescue.** Cleaning the prediction (sigma 2 smoothing,
   specks under 400 px merged into their neighbour) erases small brown
   lesions, so they are recovered from the unsmoothed prediction. A
   non-green spot of 20–3000 px is marked brown, core and halo, if all of
   these hold:
   - at least 60 % of its 3 px ring is green and at most 30 % is
     background;
   - at least 20 % of the spot is brown;
   - it is at least 3 px from the contour border;
   - its a\* is at least 6 above its ring's;
   - it is not bluish (mean b\* ≥ 0).

The docstring of `autolabel_color_hsv_v2.py` explains the diagnosis
behind each rule.

## Folder layout

```
hsv_hgb_v2_classifier/
  autolabel_color_hsv_v2.py      main script: train / label / all
  leaf_autolabel_v3.py           contour model v3 (imported)
  leaf_autolabel_sam.py          SAM 2.1 contour refinement (imported)
  color_utils.py                 colour features, I/O, cleaning, metrics, figures
  sam_cacao_labeler_3class.py    GUI to correct the 3-class masks
  requirements.txt
  .gitignore                     only code is versioned
  --- local only (not versioned) ---
  plant_dataset/<plant>/visit_<date>/<photo>.JPG                photos (32)
  masks_3class/<plant>/dataset/annotators/Gissel/masks/*_mask.tif  corrections (15)
  models/leaf_model_v3.joblib                 contour v3
  models/sam2_leaves_tuned.pt                 tuned SAM 2.1 decoder + prompt encoder
  models/sam2.1_hiera_base_plus.pt            SAM 2.1 base checkpoint (Meta)
  models/hsv_hgb_v2_color_classifier.joblib   colour classifier v2
  outputs/                                    everything the script writes
```

Photos, masks, models and outputs are not in Git (`.gitignore`). To set
up a new machine:

1. Copy the 32 RGB photos of `data/` into `plant_dataset/` with the same
   `plant_XX/visit_YYYY-MM-DD/` structure.
2. Copy the corrected masks into `masks_3class/`.
3. Put the SAM 2.1 base checkpoint in `models/`. It can also go in the
   repository's `models/` (see `docs/DATA_MANIFEST.md`), or you can set
   the `SAM2_CHECKPOINT` environment variable.
4. Run `train` to rebuild the rest. If `models/` has no contour models,
   `train` also trains v3 + SAM (GPU required; this is the slow step).

## Setup

Windows 11, Python 3.14. Install PyTorch with CUDA first (tested:
torch 2.11.0+cu128), then:

```
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/sam2.git"
```

Labelling uses the GPU for SAM. Without CUDA, the contour comes from v3
only.

## Usage

Run from this folder:

```
python autolabel_color_hsv_v2.py all                # train + label
python autolabel_color_hsv_v2.py train              # reuses models/ for the contour
python autolabel_color_hsv_v2.py train --retrain    # also retrains v3 + SAM (GPU, slow)
python autolabel_color_hsv_v2.py label              # label with the saved models
```

| Option | Meaning |
|---|---|
| `--annotator NAME` | whose corrections are used (default `Gissel`) |
| `--dataset`, `--annotations`, `--models`, `--output` | override the folders above |
| `--steps N` | SAM tuning steps with `--retrain` (default 1500) |
| `--jobs N` | worker processes for v3 |
| `--no-lesions` | turn off the small-lesion rescue |

The run is deterministic: fixed seeds, HGB `random_state=0`, the same
balanced sampling. Running `train` again on the same data gives the same
classifier, and `label` gives the same masks.

### Outputs (`outputs/`)

| File | Content |
|---|---|
| `learned_hsv_indices.json` | per-class percentiles (p5–p95) and mean of H, S, V, Lab L and chroma, for refined and original labels |
| `color_evaluation_lopo.csv` | LOPO metrics per method, target and left-out plant (`ALL` = pooled) |
| `color_evaluation_lopo_per_image.csv` | mean IoU per photo and method |
| `masks/<plant>/dataset/masks/*_mask.tif` | 3-class masks (corrected photos are copied unchanged) |
| `masks/<plant>/dataset/overlays/*_overlay.jpg` | overlays in the labeler colours |
| `panels/*.jpg` | photo next to its mask |
| `annotator_suggestions/` | the corrections with the chroma rule applied, for the annotator to review (they replace nothing) |
| `metrics_summary.csv` | per photo: origin, marked lesions, % green / yellow / brown, % senescent, foliage area, mean GLI, mean hue, direct HSV percentages, problem-group checks |
| `composition_per_visit.png` | stacked bars green / yellow / brown per plant and visit |

## Results (LOPO over the 15 corrected photos, plants 01–04)

Target = refined labels. "Lesion recall" counts how many of the 667
small lesions in the ground truth come out brown.

| Method | Mean IoU | IoU green | IoU brown | IoU yellow | Lesion recall |
|---|---|---|---|---|---|
| **v2 with lesion rescue (used)** | **88.98** | 98.8 | 92.8 | 75.4 | **55.2 %** |
| v2 without lesion rescue | 89.73 | 98.8 | 93.6 | 76.8 | 37.5 % |
| baseline trained on original labels | 57.47 | 99.0 | 53.9 | 19.5 | 13.0 % |
| hue rule 22/35 (reference) | 57.28 | 99.4 | 52.8 | 19.6 | 12.0 % |

Lesion rescue is kept even though it costs 0.75 IoU. The ground truth has
almost no small spots, because the earlier cleaning erased them before
correction. In a visual review, ~85 % of the rescued spots "without GT"
were real lesions.

With v2, 95.2 % of the dull pale pixels and 93.1 % of the dull dark
pixels come out brown. The baseline managed 5.1 % and 4.5 %. Of the vivid
chlorosis pixels, 74.8 % stay yellow.

## Correcting masks with the GUI

```
# review or extend the corrections used for training (masks_3class/)
python sam_cacao_labeler_3class.py --annotator Gissel

# correct the automatic masks written by 'label'
python sam_cacao_labeler_3class.py --masks outputs/masks --annotator Gissel
```

In the GUI, open a visit folder such as
`plant_dataset/plant_05/visit_2026-07-06`. Each photo opens with your
saved correction if there is one, otherwise with the automatic mask. A
save writes only to `<masks>/<plant>/dataset/annotators/<NAME>/`.

Retraining with the new corrections can go two ways:

- copy them into `masks_3class/<plant>/dataset/annotators/<NAME>/`, or
- run `train --annotations outputs/masks --annotator <NAME>`.

In both cases, run `label` afterwards.

Keys: `S` SAM points and box, `B` brush, `E` eraser, `L` lasso, `W` wand,
`P` polygon, and `G` / `D` / `Y` to pick the class green / brown / yellow.

## Blind reference points (grid-point labeller)

`grid_point_labeler.py` collects the reference labels for the accuracy test
of the RGB severity paper. Three annotators answer one question per point
(healthy, chlorotic, necrotic, uncertain, not leaf) on the same photos,
independently. No mask or classifier output is ever loaded in its window.

For this study distribute the personal ZIPs described in the
[coordinator instructions](../docs/paper/README.md). Keep the existing
point files frozen. The commands below document the underlying utility.

```
py grid_point_labeler.py generate --set calibration        # once (done)
py grid_point_labeler.py generate --set heldout            # once (done)
py grid_point_labeler.py annotate --annotator NAME --set calibration
py grid_point_labeler.py calibrate --annotator NAME        # feedback vs the corrected masks
py grid_point_labeler.py annotate --annotator NAME --set heldout
py grid_point_labeler.py status
py grid_point_labeler.py comment --annotator NAME --set heldout --image <stem> --text "..."
py grid_point_labeler.py atlas --candidates     # candidate patches by colour group (boxes 1-4)
py grid_point_labeler.py atlas                  # example sheets from grid_points/atlas_selection.csv
```

The agreed class rule is `grid_points/criteria.md` (F1 in the window shows it with
the example sheets). The annotator guide for the team is
`docs/paper/planning/annotator_guide.pdf`, packaged by `docs/paper/planning/build_rater_kits.py`.

- **Which photos**: `grid_points/heldout_images.txt` (boxes 5-8)
  and `grid_points/calibration_images.txt` (boxes
  1-4). `generate` can rebuild a set only until somebody labels it.
- **Points**: a 10 px grid with a random offset. Nodes are drawn from five
  strata of the reference mask (green, yellow, brown, background within
  25 px of the leaves, far background): 150 per held-out photo, 60 per
  calibration photo. Seed 20261209 + CRC32 of the photo stem. Strata and
  design weights are in `grid_points/design/`, which annotators should not
  open; metrics must use those weights.
- **Window**: zoomed crop with a marker around the target pixel and a small
  context view. Keys: `G`/`1` healthy, `Y`/`2` chlorotic, `D`/`3` necrotic,
  `U`/`4` uncertain, `X`/`5` not leaf. `Left`/`Right` move back and forth,
  `+`/`-` zoom, `Space` hides the marker, `P` pauses, `F1` shows
  `grid_points/criteria.md`, and `Ctrl+Enter` submits the image.
  Answers are saved at once, and the timer stops when the window loses
  focus. Images and points come in a different random order for each
  annotator.
- **Output**: `grid_points/annotations/<set>/<session>/<NAME>/<stem>.csv`
  holds one row per point with its dwell time. The `.json` next to it holds
  the sittings, active time, screen and comment. A submitted image is made
  read-only. Victor's intra-rater repeat uses `--session repeat`.
