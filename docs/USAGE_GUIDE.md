# Usage guide — how to run the framework

Step-by-step operating manual. For the map of what each folder and script
is, see [README.md](../README.md); for *why* each methodological decision
was taken, [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md).

---

## 0. Before starting (once)

| requirement | version used | what for |
|---|---|---|
| Python | 3.14.5 (native Windows, **not** WSL) | everything |
| numpy, scipy, pandas | 2.4.6 / 1.17.1 / 3.0.3 | computation and tables |
| opencv-python | 5.0.0.93 | co-registration, morphology, masks |
| scikit-image | 0.26.0 | Otsu threshold |
| matplotlib, Pillow, tifffile | 3.10.9 / 12.2.0 / 2026.7.31 | figures and image reading |
| exiftool | 13.59 | XMP metadata of each band (script 01) |
| **only for SAM2** ↓ | | |
| torch, torchvision | 2.11.0**+cu128** / 0.26.0+cu128 | neural network on the GPU |
| sam2 | 1.1.0 (from PyPI) | the model |
| checkpoints | `models/*.pt` (485 MB) | the trained weights |

```powershell
pip install -r requirements.txt
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

**exiftool** is found in this order: the `EXIFTOOL` environment variable
(full path to the executable), then `exiftool` on the PATH, then
`~/exiftool/exiftool.exe`. Check with `exiftool -ver`.

**Note on CUDA**: the reference machine has an RTX 5060 Laptop GPU
(Blackwell, compute capability 12.0). The common PyTorch builds (cu121,
cu124) do **not** ship kernels for that architecture — the **cu128** build
is needed. The NVIDIA CUDA Toolkit does not have to be installed
separately: the PyTorch wheel carries its own runtime.

**The `spectral` and `exg` methods do not need torch or a GPU.** SAM2 is
needed for the `sam2` method and for scripts 12 and 22 (which feed the
severity scripts 19-21), so a full reproduction needs it.

**Data and checkpoints**: `data/` and `raw_data/` must be restored from the
git history first. See [DATA_MANIFEST.md](DATA_MANIFEST.md) — what
comes with the repository, what has to be downloaded, and the SHA-256 of
every file.

### Check that the environment is healthy

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
It must print `2.11.0+cu128 True`. If it says `False`, the GPU is not being
detected and only `spectral` and `exg` will work.

---

## 1. Reproduce everything

```powershell
cd pipeline
python run_all.py
```

For the RGB paper alone (scripts 24-29), `python run_all.py --stage F`
uses the local folders of `hsv_hgb_v2_classifier/`. Use scikit-learn 1.8.0
for the archived HGB model. Script 28 produces the exclusion and transfer
tables. Script 29 defers scoring until all four private returns pass
verification. See the [coordinator instructions](paper/README.md).

`run_all.py` runs the steps below as separate processes, in dependency
order, and appends the duration of each to `pipeline/outputs/run_log.txt`.
If a step fails it stops and tells you how to resume:

```powershell
python run_all.py --list          # print the numbered steps
python run_all.py --from 17       # resume from step 17
python run_all.py --only 26 27 28 # run only the severity scripts 19, 20, 21
```

| stage | steps | what it produces | time (reference run) |
|---|---|---|---|
| A. Indices | 1-16 | cubes; per method: master_indices, metrics, statistics, figures, descriptives | 42 min (of which ~26 min the first-time cube build) |
| B. Segmentation | 17-24 | masks npz, mask evaluation, confusion matrix, RGB→MS transfer audit, M1-M4 RGB colorimetry | 51 min |
| C. Severity | 25-28 | Mission 4 masks; HSV, CIELAB-baseline and GNDVI-baseline severity | 4 min |
| D. Diagnostics | 29-34 | saturation / plastic-vs-leaf grids of 5 captures | 2.5 min |
| E. Deliverables | 35 | figures of the extended abstract | <1 min |
| **total** | | | **≈ 100 min** |

The first step builds the 24 reflectance cubes from the raw TIFFs (band-to-
band ECC co-registration), which is the slowest part. The cubes are cached
in `pipeline/outputs/cubes/` and reused afterwards: **deleting a cube is
safe**, it is rebuilt on the next run.

### Running a single method

The index scripts accept the mask method as an argument:

```powershell
python run_pipeline.py sam2
python 07_full_metrics.py sam2
python 06_advanced_statistics.py sam2
python 08_metric_figures.py sam2
python 17_mission_descriptives.py sam2
```

Valid methods: `spectral`, `exg`, `sam2`. Each writes to its own folder
(`outputs/<method>/`), so **running one never overwrites the results of
another**. Without an argument they use `paths.DEFAULT_METHOD` (`exg`).

### Severity order (strict)

```powershell
python 22_mission4_ingest.py                 # Mission 4 photos + SAM2 masks (GPU)
python 19_color_severity.py --severity-only  # HSV severity, writes color_severity.csv
python 20_baseline_severity.py               # CIELAB vs the plant's own M1 baseline
python 21_gndvi_baseline_severity.py         # GNDVI vs the plant's own M1 median
python 23_color_range_analysis.py            # yellow->brown range + dominant colours of the damage
```

- **12 → 22 → 19**: 19 reads the `.npz` masks of M1-M3 (script 12) and M4
  (script 22).
- **19 → 20**: 20 reads `color_severity.csv` to cross-check pixel counts.
- **15 (sam2) → 20**: the mask figures of 20 include the SAM2 panel cropped
  from `segmentation/figures/sam2/fig_bands_plant_XX.png`.
- **cubes → 21**: 21 computes GNDVI from the cubes.
- **20 → 23**: 23 imports 20 (read-only), recomputes its severities and
  quadrant counts and stops if any differs; it writes only to
  `outputs/color_palette_analysis/` and never touches the outputs of 19-22.
- 19, 20 and 21 **empty their output folders** before writing.
- `--severity-only` skips Part 1 of 19 (exporting ~640 PNG/TIF of every
  `.npz` layer to `outputs/segmentation_visual/`, which nobody else uses).
- 20 and 21 accept `--layer prod_exg` (default `prod_sam2`) and
  `--n-pixels N` (default: the smallest mask of each variety group).

---

## 2. Where each result goes

Everything under `pipeline/outputs/`:

```
<method>/tables/master_indices.csv      one row per capture: median and IQR of each
                                        index, n pixels, % of saturated RE
<method>/tables/full_metrics.csv        24 captures × 8 indices × ~25 statistics
<method>/tables/pixel_correlation.csv   R² matrix between indices, pixel level
<method>/tables/capture_correlation.csv R² matrix between indices, capture level
<method>/tables/incidence_severity.csv  incidence / severity / affectation
<method>/tables/distribution_statistics.csv  distribution per capture
<method>/tables/reference_metrics.csv   Cohen's d and Wasserstein against controls
<method>/tables/mission_descriptives.csv     mean, median, min, max, SD... per plant and mission
<method>/tables/latex/                  the same descriptives as LaTeX tables

<method>/figures/series_GNDVI.png       evolution per plant across the visits
<method>/figures/heatmap_GNDVI.png      plant × visit, annotated
<method>/figures/boxplot_GNDVI.png      spread within each capture
<method>/figures/est_*.png              variance, power, plant effect, dose-response
<method>/figures/met_*.png              R² matrices, index families, Moran, incidence
<method>/maps/                          72 QA PNGs: one map per capture and index
<method>/pixels/                        72 arrays with all valid pixels

segmentation/                           comparison BETWEEN methods (scripts 09-16)
color_severity/                         script 19
baseline_severity_m1/                   script 20, by group (Nacional / CCN51)
gndvi_baseline_severity_m1/             script 21, by group
diagnostics/                            test_full_diagnostic.py
run_log.txt                             duration of every step of run_all.py
```

---

## 3. Adding new data (one more mission)

1. Copy the captures from the SD card to `raw_data/MissionN_.../`.
2. Create the destination folders and copy the 4 bands + the JPG of each
   plant by hand:
   ```
   data/plant_01/visit_YYYY-MM-DD/
       DJI_..._MS_G.TIF   _MS_R.TIF   _MS_RE.TIF   _MS_NIR.TIF   ..._D.JPG
   ```
   This is done by looking at the `_D` JPG of each capture to know which
   plant it is (the number of stones on the stick in the lower-left corner
   is the plant number). There is no script that automates it: with 8
   plants it is faster and more reliable by hand.
3. Add the new date to the `VISITS` list in the scripts that have it fixed
   (`grep -n "VISITS =" pipeline/*.py`).
4. Run `python run_all.py`.

---

## 4. If something fails

| symptom | likely cause | what to do |
|---|---|---|
| `FileNotFoundError` with a path containing `data` | a relative path was used | use `paths.DATA`; never `"data/..."` |
| `exiftool` not found / empty metadata | exiftool not on PATH | set `EXIFTOOL` to the full path of the executable |
| `torch.cuda.is_available()` is `False` | PyTorch build without kernels for the GPU | reinstall from the cu128 index |
| `ModuleNotFoundError: sam2` | package missing | `pip install sam2==1.1.0` |
| SAM2 is very slow the first time | loading 324 MB of weights | normal; it is then cached in the process memory |
| a capture fails and the batch continues | `process_batch()` catches the error per capture | read the message: usually a band missing in that folder |
| `UnicodeEncodeError` printing | Windows console code page | run with `PYTHONUTF8=1` (run_all.py sets it) |
| the numbers changed and should not have | run with another mask method | check which folder the output went to |

---

## 5. What NOT to do

- **Do not version `models/`** (485 MB) nor `pipeline/outputs/cubes/`
  (3.7 GB): GitHub rejects files over 100 MB.
- **Do not compare results between different mask methods** without saying
  so explicitly. `outputs/spectral/` and `outputs/exg/` contain numbers
  computed on different masks; mixing them in one table without saying so
  leads to false conclusions.
- **Do not use `sam2` to compute leaf indices** without first reading
  `outputs/segmentation/tables/mask_evaluation.csv`: SAM2 fills the gaps
  between leaves with pot, soil and shadow (2.1% incorporated background in
  production). It is meant for canopy area or growth, not for averaging
  leaf indices.
- **Do not put hand-made tables or figures in `pipeline/outputs/`**: every
  file there must be regenerable by a script.
