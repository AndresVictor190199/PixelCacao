# PixelCacao

Vegetation indices and leaf-severity metrics for cacao seedlings from
**proximal multispectral photos** (DJI Mavic 3M fixed on a ladder, camera ~1.98 m
above the floor, over trays of seedlings in nursery bags). 8 plants × 4 field missions, within project LUAS-EPN
(PIM-24-01, ATA-RG group, Escuela Politécnica Nacional, Ecuador): cadmium
applied to the soil, chlorophyll response read through reflectance.

The repository holds two lines of work on the same photographs:

1. **Multispectral framework** (`pipeline/` 01-23): indices, masks and
   severity. Its results are in `pipeline/outputs/`; its raw inputs are not
   in this repository any more (see *What is not here*).
2. **RGB paper for *Plant Methods*** (`hsv_hgb_v2_classifier/`, `pipeline/`
   24-27, `docs/paper/`): how much colour drift changes RGB severity scores.
   The manuscript is [docs/paper/manuscript/manuscript.pdf](docs/paper/manuscript/manuscript.pdf).

| plant | variety | Cd dose (mg/L) | | mission | date | data |
|---|---|---|---|---|---|---|
| plant_01 | Nacional | 0 (control) | | M1 | 2026-07-06 | 4 MS bands + RGB |
| plant_02 | Nacional | 0.5 | | M2 | 2026-07-14 | 4 MS bands + RGB |
| plant_03 | Nacional | 1.0 | | M3 | 2026-07-20 | 4 MS bands + RGB |
| plant_04 | Nacional | 1.5 | | M4 | 2026-08-04 | RGB only |
| plant_05 | Nacional | 3.0 | | | | |
| plant_06 | CCN51 | 0 (control) | | | | |
| plant_07 | CCN51 | 1.5 | | | | |
| plant_08 | CCN51 | 3.0 | | | | |

This file is the **entry point**: what is here, how to run it and in what
order. Then:

| document | what it is for |
|---|---|
| [docs/USAGE_GUIDE.md](docs/USAGE_GUIDE.md) | step-by-step manual: requirements, times, adding a mission, common failures |
| [docs/METRICS_REPORT.md](docs/METRICS_REPORT.md) | what each metric means, how it is computed and what it gave |
| [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) | *why* every methodological decision was taken — the full history (22 rounds + revisions) |
| [docs/DATA_MANIFEST.md](docs/DATA_MANIFEST.md) | which data come with the repo, what to download, SHA-256 of every input |
| [docs/paper/README.md](docs/paper/README.md) | the Plant Methods paper: manuscript, figures, planning documents, how to build them |
| [hsv_hgb_v2_classifier/README.md](hsv_hgb_v2_classifier/README.md) | the 3-class labelling framework: masks, classifier, labelling windows |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | the clean re-run and how its outputs compare with the earlier ones |

---

## Reproduce

**RGB paper** (stage F; needs the local folders of `hsv_hgb_v2_classifier/`):

```powershell
pip install -r requirements.txt
python pipeline/run_all.py --stage F          # scripts 24-29, scores deferred until all four returns
python docs/paper/build_manuscript.py         # the manuscript
```

**Multispectral framework** (stages A-E; needs the raw data back first):

```powershell
git restore --source 60c35f7 -- data raw_data deliverables   # 147 files, from the history
# put the two SAM2 checkpoints in models/     (docs/DATA_MANIFEST.md); torch cu128: docs/USAGE_GUIDE.md
python pipeline/run_all.py
```

`run_all.py` runs the steps in dependency order (A-E ≈ 100 min on an RTX
5060 laptop, most of it building the 24 reflectance cubes the first time),
logs each duration to `pipeline/outputs/run_log.txt`, stops at the first
failure and resumes with `--from N`. `--list` prints the steps. It says
which input folder is missing before it starts.

Requirements: Python 3.14, the packages of `requirements.txt`, exiftool
(found via the `EXIFTOOL` environment variable, the PATH, or
`~/exiftool/exiftool.exe`), and for SAM2 a CUDA GPU with torch cu128.

---

## Repository structure

```
PixelCacao/
├── README.md                  this file
├── CLAUDE.md                  brief + rules for Claude Code sessions
├── requirements.txt
├── docs/                      usage guide, metrics report, development log, data manifest
│   └── paper/                 Plant Methods paper (own README)
│       ├── manuscript/        template, references, figures, PDF
│       └── planning/          plan, summary for co-authors, guide for annotators
├── hsv_hgb_v2_classifier/     3-class RGB labelling framework (own README)
│   ├── *.py                   automatic masks, colour classifier, two labelling windows
│   ├── grid_points/           blind reference points: point sets, strata, example selection
│   └── plant_dataset/ masks_3class/ models/ outputs/        ◄ local only, not versioned
├── tools/
│   ├── make_manifest.py       writes docs/data_manifest.csv (sizes + SHA-256)
│   └── sam_labeler/           2-class SAM2 labelling window (PySide6), not part of the pipeline
└── pipeline/
    ├── paths.py               ← SINGLE source of paths. Start reading here.
    ├── run_all.py             ← reproduces every result, in order
    ├── run_pipeline.py        ← cubes + indices for one mask method
    ├── 01..29_*.py            libraries and analyses (table below)
    ├── palette.py             colour maps of the value figures
    ├── test_*.py              point diagnostics of one capture
    └── outputs/
        ├── spectral/ exg/ sam2/   one identical set per mask method:
        │                          pixels/ maps/ tables/ figures/
        ├── segmentation/      comparison BETWEEN methods: masks/ (npz), tables/, figures/
        ├── color_severity/              script 19
        ├── baseline_severity_m1/        script 20  — by group (Nacional / CCN51)
        ├── gndvi_baseline_severity_m1/  script 21  — by group
        ├── rgb_drift/         scripts 24-29 — RGB classifiers, drift sensitivity, Q95 and point validation
        ├── diagnostics/       test_full_diagnostic.py
        └── run_log.txt        durations of the last run_all.py
```

### What is not here

| folder | why | how to get it |
|---|---|---|
| `data/`, `raw_data/`, `deliverables/` | deleted from the tree on 2026-10-26 | `git restore --source 60c35f7 -- data raw_data deliverables` |
| `models/` | SAM2 checkpoints, over GitHub's 100 MB limit | download, see [docs/DATA_MANIFEST.md](docs/DATA_MANIFEST.md) |
| `pipeline/outputs/cubes/` | 24 cubes, 3.7 GB | rebuilt by the first step of `run_all.py` |
| `pipeline/outputs/color_palette_analysis/` | never committed | written by script 23 |
| photos, masks and models of `hsv_hgb_v2_classifier/` | local only | on the project computer; keep a backup |

**The reflectance cube does not depend on the mask**, so it lives apart and
is reused: trying another segmentation method never touches the raw TIFFs
again (the slowest part of the pipeline, because of the co-registration).

---

## The pipeline, step by step

| stage | script | role |
|---|---|---|
| — | `paths.py` | where every file lives (imported by all) |
| A | `01_preprocessing.py` | raw TIFF → pseudo-reflectance cube: black level 3200, saturation ≥ 60000 DN → NaN, ECC band-to-NIR co-registration, gain × exposure × irradiance normalization (library) |
| A | `02_mask_and_indices.py` | the 8 indices (GNDVI, CI_green, NDVI, RE_R, CI_RE, NDRE, MSR_RE, CVI) + the spectral mask (library) |
| A | `05_batch_indices.py` | runs the 24 captures, writes `master_indices.csv`, maps and pixel arrays (called by `run_pipeline.py`) |
| A | `run_pipeline.py [method]` | **entry point of the indices** |
| A | `07_full_metrics.py [method]` | one pass over the cubes: 8 indices × 24 captures, R² matrices, incidence/severity, Moran's I, outliers |
| A | `06_advanced_statistics.py [method]` | distribution, variance decomposition, ICC, Cohen's d, Wasserstein, power/MDE, dose-response |
| A | `08_metric_figures.py [method]` | figures of the metrics (reads 07) |
| A | `10_explanatory_figure.py [method]` | didactic synthetic figure of the metrics |
| A | `17_mission_descriptives.py [method]` | mean, median, min, max, range, SD, variance, p01/p99 per plant and mission; heatmaps; variation between missions; LaTeX tables |
| B | `11_rgb_mask.py` | ExG / SAM2 on the RGB + RGB→MS registration and mask post-processing (library; its main writes `rgb_mask_comparison.csv`) |
| B | `12_mask_evaluation.py` | the 4 masks of the 24 captures vs an HSV colour reference: contamination, recall, purity, IoU, **confusion matrix**; writes the `.npz` masks |
| B | `13_mask_figures.py`, `14_exg_vs_sam2.py` | figures of that comparison |
| B | `15_mask_transfer.py exg\|sam2` | audit of the RGB→MS homography; per-band figures per plant |
| B | `09_segmentation.py` | GrabCut backend — evaluated and **discarded**, kept as a record |
| B | `16_rgb_color_missions.py` | RGB colorimetry of the **4** missions (M4 has no MS bands): % green, % senescent, foliage area |
| C | `22_mission4_ingest.py` | copies the 8 M4 photos to `data/` and builds their SAM2 `.npz` on the native RGB frame (GPU) |
| C | `19_color_severity.py --severity-only` | leaf severity by HSV colour (healthy / chlorosis / necrosis) on the `prod_sam2` mask |
| C | `20_baseline_severity.py` | severity in **CIELAB** against each plant's own Mission 1 centroids (ΔE to the nearest); rarefaction to constant N per group; quartering Q1-Q4 |
| C | `21_gndvi_baseline_severity.py` | severity by **GNDVI** = % of pixels below the plant's own Mission 1 median (M1 = 50 % by definition); skips M4 (no NIR) |
| C | `23_color_range_analysis.py` | chromatic range of the **damaged** pixels on a fixed yellow→brown axis (CIELAB hue) and 6 dominant colours (K-means), per capture, whole leaf and per quadrant Q1-Q4. Imports 20 read-only and aborts if its severities differ; writes only to `outputs/color_palette_analysis/` |
| D | `test_full_diagnostic.py plant visit`, `test_saturation.py plant visit` | saturation and plastic-vs-leaf diagnostic of one capture |
| E | `deliverables/extended_abstract/make_figures.py` | the 3 figures of the extended abstract |
| F | `24_rgb_severity_classifiers.py` | the 7 per-pixel RGB severity classifiers of the Plant Methods paper (HSV hue rule, CIELAB / YCbCr centroids, Gaussian mixture, RBF SVM (Nystroem), HGB v2, rebuilt M1-referenced centroid) on the same pixels; writes `classifier_definitions.csv` and `training_label_changes.csv` (library + main). Reads `hsv_hgb_v2_classifier/` |
| F | `25_drift_sensitivity_mdc.py` | colour-drift sensitivity (per-channel gains in linear light sized by the floor ΔE) and MDC95 from the 96 measured between-session drifts, plant-level bootstrap CIs; EXIF covariates; writes to `outputs/rgb_drift/` |
| F | `26_classifier_comparison.py` | paired (tray-by-tray) comparison of the 7 classifiers on the tables of script 25: differences of β and MDC95 with CIs, and observed changes against MDC95; exploratory |
| F | `30_decision_rule_analysis.py` | exploratory, one factor at a time: why the centroid classifiers drift more. 16 Gaussian decision rules (CIELAB or a\*b\* × centroid / LDA / QDA / 3-component mixture × equal priors or prior^0.7), M1-referenced QDA, naive Bayes on HSV, one-class healthy model, and checks of the hue rule, the mixture size and the SVM approximation, on the same pixels and drifts as script 25 (whose seven classifiers it recomputes and checks). Writes `decision_rule_*.csv` and `fig_decision_rule_ladder.png`; does not change scripts 24-26 or their tables |
| F | `27_image_quality.py` | per-photo mask area, clipping, Laplacian variance and fixed-mask HGB smoothing sensitivity |
| F | `28_rgb_robustness.py` | session and tray omissions, transfer from alternative reference regions and temporal comparisons |
| F | `31_floor_region_check.py` | which floor strip each photo used, whether it is the same piece of floor between photos, and $Q_{95}$ with the gains of the upper or lower strip (~10 min) |
| F | `29_point_validation.py` | check private returns, then score agreement and the seven methods after closure (and, in a separate table, the rules of script 30). See [coordinator instructions](docs/paper/README.md) |

The manuscript calls the archived MDC95 statistic Q95. It describes simulated changes conditional on the gain scenarios. Repeatability on unchanged targets remains unmeasured.
| — | `18_extract_submasks.py` | interactive crops of hand-drawn boxes on the GNDVI maps (not in `run_all.py`) |

There are no `03_`/`04_` (calibration to absolute chlorophyll, discarded
before being written). The absolute-baseline scripts that once used `23_`/`24_`
were removed on 2026-09-30; `23_` now names the chromatic-range analysis and
`24_`/`25_` (2026-12-09) the RGB classifiers and drift analysis of the Plant
Methods paper. See the development log.

### The three mask methods

Compared in script 12 against an independent colour reference (24
captures, production stage, `segmentation/tables/mask_evaluation.csv`):

| method | tarp inside | recall of unambiguous green | role |
|---|---|---|---|
| `spectral` | 9.6 % | 71.5 % | historical |
| **`exg`** | **0.005 %** | 85.5 % | **this experiment** — leaf pixels (default, `paths.DEFAULT_METHOD`) |
| `sam2` | 2.1 % | 89.4 % | prompt-based object model; used by the severity scripts (`prod_sam2`) and for canopy-area work |

ExG = excess green `(2G−R−B)/(R+G+B)` + Otsu on the RGB photo; the blue
tarp falls on the opposite side of zero from the leaf. SAM2 segments the
plant *object*, so it fills the gaps between leaves with pot, soil and
shadow — right for canopy area, not for averaging leaf indices.

### Reading the severity outputs (19-21)

- **`Total_Global_Severity_pct` / `L1_Global_Severity_pct`** is the figure
  per capture: damaged pixels / mask pixels × 100.
- **20 and 21 are read as change against Mission 1 of the same plant**
  (`L1_Change_vs_M1_pts`). Each plant has its own rule, so absolute
  severities are not compared between plants.
- **Rarefaction**: 20 and 21 sub-sample each mask at random (fixed seed)
  down to the N of the smallest mask **of its group** (Nacional / CCN51).
  It equalizes sample size without changing what is estimated (standard
  error ~0.07 pts).
- **Quartering**: the mask is split into Q1-Q4 by the cross through its
  centroid **in each capture**. It measures heterogeneity within the plant;
  the quadrants are **not** the same physical area between missions.
- **M4 is RGB only** (no NIR, mask in the native frame): it enters 19 and
  20, 21 skips it. Comparable as a trend, not to the decimal.

---

## Known traps

- `data/` (when restored) is a **sibling** of `pipeline/`, not a subfolder. Use
  `paths.DATA`, never a relative `"data/..."`.
- Numbered scripts cannot be `import`ed normally (a module name cannot
  start with a digit). They are loaded with the `_import()` helper by file
  path. `paths.py` can be imported directly.
- SAM2 needs torch with CUDA **cu128** on Blackwell GPUs (RTX 50xx, sm_120;
  the cu121/cu124 builds have no kernels for it). The torch imports are
  inside the functions, so ExG and spectral work without torch.
- The figures of script 20 crop the SAM2 panel from
  `segmentation/figures/sam2/fig_bands_plant_XX.png`: run 15 with `sam2`
  before 20 (`run_all.py` does).

## Authors

Ing. Victor Berrazueta (framework, indices, segmentation); Gissel Davila
(severity scripts 19-22 revision, SAM2 labelling tool, extended-abstract
figures). Supervisor: PhD. Esteban Valencia. Project director: PhD. Jenny
Ruales.
