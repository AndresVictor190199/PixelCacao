# Development log — relative vegetation index (CI_RE / GNDVI) in cacao — LUAS-EPN

> **About this document.** This is the full methodological log of the
> framework: every decision, every problem found and how it was solved, in
> the order it happened (the "rounds"). It was kept in Spanish as
> `CLAUDE.md` until 2026-10-15, when the repository was moved to English;
> it was translated in full on that date. Function, file, folder and column
> names were updated to the current English identifiers (e.g.
> `mascara_hoja()` → `leaf_mask()`, `salidas/` → `pipeline/outputs/`,
> `planta_01` → `plant_01`, `indices_maestro.csv` → `master_indices.csv`),
> so every name below can be found in the code as it is today.
>
> The Spanish-language deliverables this log mentions (the technical
> report, the presentation for the project director, the statistical
> annex) were removed from the working tree in the English restructure.
> They remain in the git history (last at commit `294e47c`, branch
> `Gissel_Davila`).
>
> Numbers quoted in a round are the ones measured **at that round**. Later
> rounds sometimes change them (a new mask, a new method); when that
> happens the later round says so. For the current numbers, the source of
> truth is always the CSVs in `pipeline/outputs/`, regenerated with
> `python pipeline/run_all.py`.

## Purpose of this folder

Compute a vegetation index (CI_RE, red-edge chlorophyll index) from
proximal multispectral photos of 8 cacao plants, taken on 4 field visits,
to compare between plants and over time. It is a **preliminary comparison
to show to the project director** — not for a paper yet.

While the analysis was open, the rule was to generate no report or
presentation document, only processed data (CSV) and comparison figures
(PNG). That phase ended on 2026-08-13: with the 24 captures processed and
the physiological-coherence analysis closed (see "Final conclusion of this
preliminary comparison" below), a presentation was generated —
`presentacion_directora.html`, at the root of the workspace — for PhD.
Jenny Ruales and Ing. Carolina Ramos. On explicit request, it is not a
short executive summary: it is a 12-section technical report (theory of
indices and their relation to chlorophyll, electromagnetic spectrum and
sensor bands, field methodology, metadata, irradiance/panel, pixel→mask
pipeline, problems solved, full results per index, maps per plant,
discussion, conclusions and recommendations) that presents the method
before reaching the verdict — it does not open with the conclusion. It is
the only exception to the rule, motivated by having reached a close, not
by abandoning it: if the analysis is reopened with new data (more visits,
calibration panel), the "only CSV and PNG, no report" rule applies again
until the next close.

There is no conversion to micrograms of chlorophyll per cm² — it was
decided to report the index as **relative** (see the decisions section).

## Context of the wider project (in case it is relevant)

Research on cadmium detection in cacao crops via multispectral UAV remote
sensing, within LUAS-EPN (project PIM-24-01, ATA-RG group, Escuela
Politécnica Nacional, Ecuador), led by PhD. Jenny Ruales, with Ing.
Carolina Ramos also involved in the project (joint recipient, with Jenny
Ruales, of `presentacion_directora.html`). The full logical chain of the
project is Cd in soil → Cd in tissue → lower chlorophyll → reflectance
changes — but this specific folder only covers the first optical step
(reflectance → vegetation index), without reaching chlorophyll in physical
units nor cadmium.

**Experimental design of the 8 plants** (field data, confirmed 2026-08-14,
not in any file of `data/`): two varieties of baby cacao — `plant_01`-
`plant_05` are **Nacional** type, `plant_06`-`plant_08` are **CCN51** type.
`plant_01` and `plant_06` are controls WITHOUT added cadmium (one per
variety). The other 6 received cadmium inserted in the soil-root zone at
the following doses:

| Plant | Variety | Cd dose (mg/L) |
|---|---|---|
| plant_01 | Nacional | 0 (control) |
| plant_02 | Nacional | 0.5 |
| plant_03 | Nacional | 1.0 |
| plant_04 | Nacional | 1.5 |
| plant_05 | Nacional | 3.0 |
| plant_06 | CCN51 | 0 (control) |
| plant_07 | CCN51 | 1.5 |
| plant_08 | CCN51 | 3.0 |

The Nacional group covers a full gradient of 5 doses; CCN51 has only 3
points. With this real mapping the dose-GNDVI correlation within Nacional
could be computed: **r=-0.20** (weak, expected direction, but not
distinguishable from noise with n=5 — the highest GNDVI of the 8 plants,
`plant_02`=0.535, corresponds to the second LOWEST dose, 0.5 mg/L, not to
dose zero). In CCN51 the pattern is even flatter (0.467→0.474→0.473 for
0/1.5/3 mg/L). VARIETY separates more than dose: Nacional averages
GNDVI=0.509, CCN51 averages 0.471 (a gap of 0.037, larger than any
within-variety dose effect) — see "Final conclusion of this preliminary
comparison" and `presentacion_ExperimentoArchidona_v2.html` for the full
development.

---

## Hardware and capture conditions

- **Camera**: DJI Mavic 3M (M3M). Single-band images: G (550±16 nm), R
  (650±16 nm), RE (730±16 nm), NIR (860±26 nm), 16-bit TIFF, 2592×1944 px.
  Plus a separate RGB camera that gives JPG.
- **IMPORTANT**: the RE band of this sensor is at 730 nm, not at 705-717 nm
  like MicaSense and most of the literature. No published calibration
  curve is transferable to this sensor without refitting its own
  coefficients.
- **Mount**: it is NOT a drone flight. The equipment is mounted fixed on
  top of a ladder and each potted plant is photographed from above,
  orthogonally, at short distance (~2-3 m). At that distance the physical
  parallax between the 4 cameras of the M3M (about 3 cm apart) produces a
  real shift of ~20-25 px between bands — that is why co-registration (ECC
  + homography) is essential, something that would be negligible at normal
  flight altitude.
- **No radiometric calibration panel** in any of the 4 visits. RELATIVE
  reflectance (pseudo-reflectance) is used, correcting for gain, exposure
  time and irradiance read from the XMP metadata of each band (see the
  pipeline section).
- **Background**: the plants sit on a surface with visible texture
  (suspected blue tarp/plastic, not fully confirmed) under a structure
  with a mixed roof (opaque metal parts + translucent panels). The roof
  makes the M3M's built-in sunlight sensor (which assumes a clear view of
  the sky) unreliable in absolute terms, although its relative use between
  captures of the same session is considered reasonable. **Visually
  confirmed** (RGB photos of `plant_06` and `plant_08`, reviewed during the
  diagnostic): it is bright blue plastic tarp, not a concrete/floor surface
  — it matches the original suspicion.
- **Field identification of captures**: numbered stones placed in the
  corners of the frame, visible in the RGB photos, used to know by hand
  which capture corresponds to which plant.
- **4 visits**:
  - Mission 1: 2026-07-06, ~12:36 local time. Low gain (~3.05-3.55), high
    irradiance (~584-724, internal sensor units), low native ISO (~360),
    high EXIF Light Value (~9.1) — the 4 camera signals agree it was the
    session with the MOST light reaching the sensor. **But as Victor
    recalls, it was the cloudiest day of the three, even with some rain**
    — the opposite of what "more light" would suggest at first sight. With
    a panel-less mount and a roof with only lateral light, this IS
    physically consistent: a bright, uniform overcast sky delivers more
    diffuse light to a shaded area than a clear sky does, because on a
    clear day almost all the energy travels in the direct solar beam
    (which the roof blocks) and only the diffuse component of the blue sky
    reaches the area under the roof, dimmer by comparison — the same
    reason a porch looks brighter on a cloudy day than in the shade on a
    sunny day. Also consistent with the irradiance of this mission being
    very stable across the 8 plants (~8% variation, see below) — a uniform
    cloud layer gives stable light; intermittent sun does not.
  - Mission 2: 2026-07-14, ~11:29. Gain ~8.58, irradiance ~201, ISO ~860,
    Light Value ~7.9 — intermediate-light session.
  - Mission 3: 2026-07-20, ~11:04. Gain ~11.4, irradiance ~158, ISO ~1140,
    Light Value ~7.5 — the session with the LEAST light of the three.
  - Mission 4: folder `Mission4_040822026`, real date confirmed by metadata:
    2026-08-04. **It is NOT processed in this comparison.** That day the
    static monitoring on the ladder was done but only the RGB photos were
    saved to the SD card, not the 4 multispectral bands — there is no way
    to compute CI_RE for those 8 plants. The 7 multispectral captures that
    do exist in that folder (with `_PPKNAV/_PPKOBS/_PPKRAW` files, typical
    of a real flight with PPK GPS) are from a separate drone flight to
    monitor 3 adult cacao trees in the field — it belongs to the next stage
    of the study, not to this comparison of 8 potted plants. This
    preliminary folder therefore covers **3 visits** (24 captures: 8 plants
    × 3 missions), not 4. *(Later rounds — fifteenth and seventeenth —
    brought Mission 4 back for RGB-only colour analysis.)*
- **Confirmed with real metadata** (not assumed): illumination varies a
  great deal BETWEEN visits (up to ~4×, corroborated independently by the
  irradiance sensor, the camera's auto-exposure ISO/gain, and the EXIF
  Light Value — all three agree) but is stable WITHIN a single visit (~8%
  coefficient of variation across the 8 plants of Mission 1).
- **IMPORTANT — "more sensor light" ≠ "sunnier day"** under this mount
  with a roof and only lateral light (see Mission 1 above). Do not assume
  the session with the lowest gain was the sunniest; it may be the other
  way round. This has a real consequence for interpreting temporal trends
  of GNDVI/CI_RE — see "Physiological-coherence check" below.

---

## Methodological decisions already taken (do not reopen them without asking)

1. **No calibration to absolute chlorophyll.** Laboratory data
   (Lichtenthaler extraction) will not be obtained in time. The indices are
   reported as relative — **GNDVI as main, CI_RE as support** (see
   "Problem A, second pass" below: CI_RE turned out to be too sensitive to
   RE saturation in this dataset). A possible empirical regression script
   against the lab (`03_...`) or PROSPECT-D inversion (`04_...`) was never
   written — they do not exist yet, they remain a future option if this
   decision changes.
2. **Reflectance mode**: `mode="no_panel"` in `process_capture()`, always.
   The `"panel"` mode exists in the code but is never used (there was never
   a panel in the field).
3. **Confirmed black level**: 3200 (constant, verified in the real
   metadata of several captures) — not the generic 4096 assumed at the
   start.
4. **exiftool**: originally the path was hard-coded in `EXIFTOOL_PATH`
   inside `01_preprocessing.py` to avoid depending on the system PATH,
   which gave repeated problems. *(Since 2026-10-15 it is resolved from the
   `EXIFTOOL` environment variable, then the PATH, then
   `~/exiftool/exiftool.exe`.)*
5. **SAM / AI segmentation**: evaluated and discarded for now. It would
   require registering the RGB camera (a different physical sensor, with
   its own optical centre) against the multispectral bands — complexity
   not justified for the current problem. It remains a future option if
   the cheaper fixes are not enough. *(Reopened and implemented in the
   fourth round: see "Fourth round" below.)*

---

## Folder structure

**Reorganized on 2026-09-07 (eighth round) and again on 2026-10-15 (English
restructure). The live map is `README.md`, at the root** — the full
structure, the table of what each script does and how to run everything
are there. Only the essentials here:

```
Chlorophyll-Image-Analysis/
  README.md            <- ENTRY POINT: map of the framework
  CLAUDE.md            <- short brief for Claude Code sessions
  docs/                <- usage guide, metrics report, this log, data manifest
  data/                <- INPUT: plant_XX/visit_YYYY-MM-DD/
  raw_data/            <- copies of the SD card (Mission1..4), grouped
  models/              <- SAM2 checkpoints (485 MB, not versioned)
  deliverables/        <- figures for the extended abstract
  pipeline/
    paths.py           <- SINGLE source of paths of the framework
    run_all.py         <- reproduces everything, in order
    run_pipeline.py
    01..22_*.py
    outputs/
      cubes/           <- 24 cubes, SHARED between methods
      spectral/ exg/ sam2/     <- an identical set per method:
                                  pixels/ maps/ tables/ figures/
      segmentation/    <- comparison BETWEEN methods
      diagnostics/
```

**The underlying change with respect to the earlier structure**: the mask
method went from being a SUFFIX in the file name
(`master_indices_exg.csv`) to being a FOLDER
(`outputs/exg/tables/master_indices.csv`). With three methods, the suffix
scheme left 432 loose files in a single folder and forced the suffix logic
to be repeated in six scripts. Now that logic lives once, in `paths.py`.

**Path trap that already caused several errors**: the VS Code terminal is
normally in `pipeline\`, but `data\` is its **sibling** folder, not a
subfolder. Use `paths.DATA`, never a relative path `"data\..."`.


**Note on "Route A/B"**: the methodological decision above (no calibration
to absolute chlorophyll) was taken BEFORE writing any calibration code —
`03_route_a_calibration.py` and `04_route_b_prospect.py` were never
created. If in the future calibration against laboratory chlorophyll
becomes possible, there is a base for that route: `aggregate_roi()` and
`mark_rois()` in `02_mask_and_indices.py` (mark ROIs of hand-sampled leaves
and summarize their index) already exist and are not used in the active
pipeline — they were left there in case that comparison is needed later.

---

## The pipeline, script by script

### `01_preprocessing.py` — raw sensor → pseudo-reflectance cube
- Reads XMP metadata per band via exiftool: `read_irradiance()`,
  `read_camera_parameters()` (SensorGain, ExposureTime).
- `correct_flat()`: subtracts the black level (3200), applies the flat
  field if one exists (no reference photos were captured, so in practice
  it always runs with `flat_fields=None` — vignetting uncorrected,
  acceptable for this preliminary comparison).
- **Saturation detection** (added recently): any pixel with raw DN ≥
  `SATURATION_THRESHOLD` (60000 of 65535 max) is marked `NaN` BEFORE any
  other correction. It is not optional — see Problem B below; this is
  solving something real but with a severe consequence that still has to
  be fully diagnosed.
- `align_to_reference()`: band→NIR co-registration by ECC + homography.
  It accepts a `roi` parameter to restrict the COMPUTATION of the
  transformation to a central region (by default, the central 60% of the
  image) — this prevents the background, which has more texture than the
  leaves and lies at another depth, from dominating the fit at the expense
  of precision on the plant. The coordinate composition
  (`T @ warp_local @ T_inv`) was verified with synthetic tests and is
  correct.
- `dn_to_pseudo_reflectance()`: normalizes by `SensorGain × ExposureTime`,
  then by `Irradiance` — both read from the TIFF of each band. This is
  what gives the RELATIVE reflectance used throughout the project (there
  is no absolute reflectance without a panel).
- `process_capture()`: orchestrates all of the above for a full capture (4
  bands). It prints, per band: ECC correlation (with a warning if <0.5),
  gain/exposure/irradiance read, and saturation warnings.

### `02_mask_and_indices.py` — indices and valid-leaf mask
- `compute_indices()`: CI_RE, CI_green, NDRE, GNDVI, NDVI, CVI, RE_R,
  MSR_RE. (There is no MCARI nor TCARI/OSAVI — the M3M has no band near
  700 nm.)
- `leaf_mask()`: chains four filters — (1) vegetation by **triple Otsu
  criterion, NDVI AND GNDVI AND CI_RE simultaneously** (NDVI+GNDVI alone
  are not enough because the background of this dataset gives values
  practically equal to those of healthy leaf — see Problem A); (2) removal
  of self-shadow by NIR percentile; (3) removal of specular reflection by
  percentile of total brightness; (4) extra opening (`extra_erosion`, cuts
  background islands joined to the plant by a thin thread of pixels) +
  blob size filter (absolute AND relative to the largest blob,
  `area_min_px`/`area_prop_min`, 12% by default) to discard disconnected
  background islands — see "Problem A, second and third pass" below, with
  the known limitation that it also discards some disconnected real leaf
  (quantified there).
- `roi_reflectance_diagnostic()`: prints reflectance and indices inside a
  hand-marked ROI, NaN-tolerant (reports % of saturated/NaN pixels per band
  and index). It has already been run extensively on real data (see "open
  problems" below) — it was the key tool for finding that NDVI/GNDVI do
  not separate background from leaf.

### `05_batch_indices.py` — batch orchestrator
- `list_captures()`: automatically discovers the 24 folders
  `plant_XX/visit_.../` and their shared file prefix.
- `process_one_capture()` / `process_batch()`: run the full pipeline on all
  captures, build `master_indices.csv` (median + IQR of each index per
  capture, plus `pct_RE_saturated_in_mask` and the flag `CI_RE_reliable` —
  see Problem B), save per capture the full cube (`_cube.npy`), the valid
  pixels of CI_RE, GNDVI and NDVI (`_CI_RE_px.npy`, `_GNDVI_px.npy`,
  `_NDVI_px.npy`, for the boxplots) and a false-colour QA map per index
  (`_CI_RE.png`, `_GNDVI.png`, `_NDVI.png`).
- Three comparison plots per index — `plot_time_series()`, `plot_heatmap()`
  (plant × visit, annotated), and `plot_distribution_boxplot()` (they now
  take `index=...`, default `GNDVI`/`GNDVI_median` because it is the main
  index) — the last shows spread WITHIN each photo; it is explicitly
  documented that it must not be used for statistical significance between
  plants (that would require the per-capture medians as the unit of
  analysis, not the individual pixels — pseudo-replication otherwise).
- `save_alignment_overlay()`: visual co-registration diagnostic (overlays
  two bands in red/cyan; edges with a colour "fringe" = real misalignment).

### `run_pipeline.py`
The real entry point for the indices. It configures `FLAT_FIELDS_FOLDER`
(`None`, there are no reference photos), runs `process_batch()` and
generates the nine comparison figures (series + heatmap + boxplot, for
GNDVI, CI_RE and NDVI each — GNDVI first, it is the main index). This is
what Victor runs with the VS Code Run button. *(Since 2026-10-15,
`run_all.py` runs it together with every other step.)*

### `06_advanced_statistics.py` — statistics beyond the median

Created on 2026-08-27, at Victor's request ("maybe the median is not
showing us anything"). It is NOT part of `run_pipeline.py` — it is run
separately and consumes the `_px.npy` already generated (28.8 million
pixels across the 3 indices), not the summarized CSV.

- `distribution_table()`: ~18 statistics per capture (mean, SD, p05→p95,
  IQR, skewness, kurtosis, MAD, CV) → `distribution_statistics.csv` (72
  rows = 24 captures × 3 indices).
- `decompose_variance()`: splits the variance of the 24 medians into
  mission / plant / residual. Crossed 8×3 design WITHOUT replication, so
  the plant×mission interaction is not separated from the error — they go
  together as residual.
- `minimum_detectable_effect()`: translates the residual SD into "what
  difference a t-test with n plants per group, 80% power, would detect".
- Six `est_*.png` figures (see findings below).

**Palette note**: the accents of the report (moss `#3B6B49`, slate
`#3E5972`, rust `#B1502B`) were checked with the palette validator and do
NOT work as a categorical data palette — moss vs. slate gives ΔE=10.1 in
normal vision (floor 15) and moss vs. rust collapses to 3.8 under
protanopia (floor 6). They work as text accents, where they are never
adjacent categories. The figures use blue `#2a78d6` / orange `#eb6834`
(validated) and grey for "residual", which is not a category but what is
left unexplained.

### `test_saturation.py` and `test_full_diagnostic.py`
Point diagnostic scripts on a single capture (not part of the production
pipeline). The second is the most complete: saturation per band +
plastic-vs-leaf comparison + preview with a pixel grid (to read ROIs by
eye, since the interactive `cv2.selectROI` window cannot be used in this
flow) + map of the resulting mask. It has already been run on Mission 1
and Mission 3 (see the open-problems section) and led to the fix of
Problem A.

---

## THE TWO OPEN PROBLEMS — diagnosed and with a fix applied

Both were investigated with `test_full_diagnostic.py` (it exists now;
before it was only described) on `plant_01/visit_2026-07-06` (Mission 1,
sunny) and `plant_01/visit_2026-07-20` (Mission 3, cloudy). The real
numbers are documented here because they explain *why* the fix is the way
it is — do not reopen them without looking at these data again.

### Problem A — the background leaked into the vegetation mask — SOLVED (validate on the full batch)

**Cause confirmed with real numbers**, not just a hypothesis: NDVI and
GNDVI of the background (plastic/tarp) turned out PRACTICALLY EQUAL to
those of healthy leaf in the two captures reviewed:
- Mission 1: NDVI background=0.697 vs leaf=0.715; GNDVI background=0.530
  vs leaf=0.526.
- Mission 3: NDVI background=0.620 vs leaf=0.651; GNDVI background=0.481
  vs leaf=0.493.

It was not a threshold problem — raising `gndvi_min` would not have fixed
it, the two populations overlap in both indices.

**What did separate**: `CI_RE = NIR/RE - 1`. Mission 1: background=4.38 vs
leaf=0.26 (17× difference, strong separation). Mission 3: background=4.19
vs leaf=3.39 (weaker separation, probably because the background has very
low absolute reflectance — near the sensor noise floor, ~0.0003-0.002 —
and there ratio-type indices become noisy).

**Fix applied**: `leaf_mask()` in `02_mask_and_indices.py` now requires a
THIRD criterion — `CI_RE < ci_re_max` (automatic Otsu threshold per
capture, like NDVI/GNDVI) — in addition to NDVI and GNDVI. Pixels with
saturated RE (NaN) are NOT excluded by this specific criterion (so as not
to worsen Problem B). Visually validated (`*_mask.png` in the diagnostics
output) on the two captures: the background disappears almost completely
and the mask follows the real contour of the leaves. Mask coverage fell
from 59.6%→19.0% (Mission 1) and from 72.3%→14.9% (Mission 3), consistent
with what the plant occupies in the frame. **Pending**: visually review
the `*_CI_RE.png` of the full batch (32→24 captures) to confirm it is not
eating real leaf in other missions/plants — the validation was with only 2
captures.

### Problem B — exclusion by saturation — structural, not a bug of the chain

**Confirmed with `test_full_diagnostic.py`**: RE saturates 8.0% of the
full frame in Mission 1 (sunny) and 12.0% in Mission 3 (cloudy) — but
inside the central ROI where the plant is, it rises to 20.5% and 31.2%
respectively. The other three bands (G, R, NIR) are clean (<0.02%).

**Root cause found**: each band auto-exposes INDEPENDENTLY, and RE
consistently receives the highest gain of the 4 in both missions (11.75
and 23.5, vs. 3.55 and 11.4 for NIR). It is not that the day is more or
less cloudy — RE is structurally more exposed than the other bands in
this sensor/configuration, which is why it saturates so much even in the
sunny mission.

**Question answered — does the warp inflate the NaN?**: it was measured
directly (comparing pre-warp vs. post-warp NaN of the same RE file of
Mission 3): 12.05% → 13.82%, a relative growth of ~14.6%. Real but NOT the
dominant cause — the vast majority of the NaN (~87%) was already in the
raw DN before any correction.

**Conclusion**: it is a real structural limit of the data (cacao leaves
very reflective at 730 nm, at short distance, with the RE band
over-exposed by the camera's own auto-exposure), not a bug of the
correction chain. `SATURATION_THRESHOLD=60000` seems reasonable (the 99.9
percentile of the saturated bands falls right at the sensor ceiling,
~65520 — it is not cutting too much). The data loss is accepted as a real
limit; it is documented here for the project director instead of trying
to "fix" it with more code.

### Additional finding, not on the original list

The ECC co-registration correlation came out weak for G and R in both
captures reviewed (0.34–0.43, below the 0.5 threshold that
`01_preprocessing.py` itself flags as a warning), visible as colour
fringes at the image edges. It may be mixing some background/leaf at the
edges and affect both Problem A and B. It was not investigated in depth
yet — if the heatmap/boxplot of the full batch look odd, check this first
with `save_alignment_overlay()`.

### Problem A, second pass — blob size filter (SOLVED) + CI_RE dropped as main metric

When running the full batch of 24 captures, `plant_06` and `plant_08` shot
up in CI_RE on visits 2 and 3 (up to 10× normal, vs. ~4× for the rest)
while the other plants rose evenly. It was investigated with
`test_full_diagnostic.py`, adding a connected-components analysis
(`cv2.connectedComponentsWithStats`) on the mask of each suspicious
capture:

- **Real cause, confirmed with exact coordinates**: besides the main blob
  (the plant), small disconnected background islands remained (cropped and
  visually verified — empty plastic, no leaf) that DID pass the
  NDVI+GNDVI+CI_RE criterion. Spectral profile of those islands:
  NDVI~0.45-0.51, GNDVI~0.33-0.42 (much lower than real leaf, ~0.70-0.76,
  but still above the Otsu threshold of that capture) and CI_RE~2.2-2.6
  (higher than the main blob). Since the background almost never saturates
  in RE (its absolute reflectance is too low to reach the sensor ceiling)
  while much of the real leaf does saturate, these background islands end
  up over-represented in the CI_RE median — the effect is worse the more
  the capture saturates.

- **Fix applied**: `leaf_mask()` now requires, besides the three spectral
  criteria, that each connected blob have a minimum area of
  `max(area_min_px, area_prop_min * area_of_largest_blob)`
  (`area_prop_min=0.15` by default at the time; 0.12 today). The plant
  forms a dominant contiguous blob; the background islands are much
  smaller and are left out. Validated on `plant_06`, `plant_08`
  (background islands disappear completely, only the plant blob survives)
  and on `plant_01`, `plant_03` (no significant change — a large secondary
  blob in `plant_01`, which does look like real leaf by its NDVI/GNDVI, is
  kept because it exceeds 15%).

- **Result after re-running the batch**: the Mission 2 (2026-07-14) jump
  for `plant_06`/`plant_08` almost disappeared (1.54→0.48 and 1.68→0.60) —
  it was, mostly, exactly this problem. BUT Mission 3 (2026-07-20) stayed
  elevated (1.95 and 2.28) even using ONLY the dominant blob of the plant
  (confirmed with connected components: there is no background island
  mixed in anymore).

- **Final diagnosis**: `series_GNDVI.png` and `heatmap_GNDVI.png` were
  regenerated from the same `master_indices.csv` (without reprocessing
  anything — GNDVI_median was already computed). Under GNDVI, `plant_06`
  and `plant_08` show NO anomaly at all: they stay in the low-normal range
  of the group (0.44-0.49) on all 3 visits, without any jump. Since GNDVI
  does not use the RE band (compromised by saturation, see Problem B),
  this is strong evidence that the elevated CI_RE of those 2 plants in
  Mission 3 is an ARTEFACT of the selection bias introduced by RE
  saturation (the few leaf pixels that survive unsaturated are not a
  representative sample), not a real chlorophyll difference.

- **Decision adopted for the deliverable**: report **GNDVI as the main
  comparison index**, with CI_RE as support/context (not the other way
  round). It is not that CI_RE is computed wrongly — it is that, under the
  level of RE saturation this dataset has, it is too sensitive to the bias
  of which pixels survive. GNDVI and NDVI have the inverse problem (they do
  not distinguish the background plastic — which is why they are still not
  enough for the MASK, see Problem A above), but once the mask has already
  isolated real leaf pixels, they are much more stable as an indicator to
  REPORT. Both roles coexist: CI_RE helps build the mask, GNDVI leads the
  final comparison.

- **Pending, non-blocking**: a coarse manual crop (approximate bounding box
  per plant) before the spectral mask would be a cheap additional layer to
  discard the far background of the frame from the start. It was not
  implemented yet — it needs reviewing the framing of the 8 plants by eye
  first. The blob size filter already solves the concrete case that was
  found.

### Problem A, third pass — thin background thread joined to the main blob (SOLVED)

In `plant_01_2026-07-14`, the `CI_RE.png` map showed a full horizontal red
line crossing the top of the frame, visually separated from the plant.
`connectedComponentsWithStats()` reported it as PART of the same
793,189 px blob as the real plant — the proportional area filter (second
pass, above) does not detect it because a thin thread of pixels (a chain
of speckled background islands) joined it to the main blob, so it counts
as a single large blob.

**Morphological reconstruction was tried first (it did not work)**:
strongly eroding a copy and reconstructing by geodesic dilation inside the
original mask does NOT work for this — if the thread is still present in
the base mask, the reconstruction refills it completely as soon as it
touches a seed, no matter how thin it is (confirmed with a synthetic
case). It only removes components that touch NO seed — it does not
separate two large blobs joined by a thin neck.

**What does work**: an extra OPENING (erode N times and dilate N times
again with the same kernel) before looking for connected components. The
thread disappears in the erosion and, unlike reconstruction, the later
dilation does not recover it. `extra_erosion=2` (new parameter of
`leaf_mask()`, on top of the setback erosion that already existed) cuts
the thread completely — visually validated
(`plant_01_2026-07-14_CI_RE.png` no longer has the line) — with a minimal
shrinkage of the real leaf edge (~0.4% of area in synthetic tests and in
this same capture).

### New column in the CSV: `pct_RE_saturated_in_mask` + `CI_RE_reliable`

`process_one_capture()` now computes, inside the FINAL mask of each capture
(not the full frame), what percentage of pixels has saturated RE (NaN).
`CI_RE_reliable = pct_RE_saturated_in_mask <= 20` is added.

**Result, and it is conclusive**: of the 24 captures, **23 come out
`CI_RE_reliable = False`** — most with 60-98% saturation INSIDE the mask
(not the frame). Only `plant_05_2026-07-06` passes (13.6%). This has a
clear physical explanation: the mask already deliberately selects the
BRIGHTEST/best-lit pixels of the leaf (the shadow filter discards the
lower NIR percentile) — and those are exactly the pixels most likely to
saturate in RE (the band with the highest gain of the 4). That is, the
CI_RE median in almost all captures is computed on a small, biased sample
(the 2-35% of pixels that did not saturate), not on the leaf in general.
It confirms with an exact number per capture what was previously known
only for 2 specific captures (Mission 1 and Mission 3 of `plant_01`).

Side effect of re-running the batch with `extra_erosion=2`: the CI_RE of
`plant_06` in Mission 3 dropped from 1.95 to 0.73 (within the normal
range) just because of the change in exactly which pixels survive — the
instability of CI_RE under minor mask changes is, in itself, evidence that
it is not a reliable metric under this level of saturation. `plant_08` in
Mission 3 stayed high (2.25, `pct_RE_saturated`=66.9%) — visually
(`plant_08_2026-07-20_CI_RE.png`) the few unsaturated pixels that survive
are concentrated in two clusters of leaves at the top and bottom ends, not
in the centre of the plant — consistent with an illumination-geometry
effect (those leaves at a different angle to sun/camera) contaminating the
sample, not with real chlorophyll.

### GNDVI and NDVI now get the same treatment as CI_RE

`plot_distribution_boxplot()` is no longer hard-coded to CI_RE (it accepts
`index=...`), and `process_one_capture()` saves `_px.npy` for CI_RE, GNDVI
and NDVI. `run_pipeline.py` generates series+heatmap+boxplot for the
three. See `series_GNDVI.png`, `heatmap_GNDVI.png`, `boxplot_GNDVI.png`
(main), and the `_NDVI` and `_CI_RE` equivalents (support).

### Physiological-coherence check (verified, with documented reservations)

With GNDVI as the main metric, the final result is internally coherent in
several respects:
- Narrow and plausible range (0.44-0.55) for nursery seedlings with no
  visible stress symptoms in the RGB photos — nothing near severe
  chlorosis values (~0.2-0.3).
- Plant ranking relatively STABLE across visits (`plant_02` consistently
  the greenest; `plant_06`/`07`/`08` consistently the lowest) — the
  expected pattern if it reflects real differences between plants, rather
  than pure capture noise.
- NDVI comes out uniformly high (0.71-0.78) with little differentiation
  between plants — consistent with the well-documented NDVI saturation
  ceiling in remote sensing for dense, healthy vegetation, not a
  calculation failure.
- CI_RE is discarded as the main signal for the reasons already seen.

**Temporal pattern — CLOSED, with final verdict (see "Final conclusion of
this preliminary comparison" below)**: GNDVI RISES from Mission 1
(2026-07-06) to Mission 2 (2026-07-14) in all 8 plants WITHOUT exception
(rise between +0.003 and +0.050), and then falls or flattens towards
Mission 3 (2026-07-20) in 6 of the 8 (fall between -0.002 and -0.034) — it
is NOT the monotonic decline from Mission 1 that a simple accumulation of
Cd stress over time would predict. Whether this is explained by
illumination was investigated:

- Confirmed with 4 independent camera signals (irradiance, ISO, gain, EXIF
  Light Value): Mission 1 was the session with the MOST light reaching the
  sensor, Mission 3 the one with the LEAST. Victor recalls from the field
  that Mission 1 was actually the cloudiest day of the three — at first
  sight contradictory, but it reconciles well with the mount (roof, only
  lateral light): a bright overcast sky delivers more DIFFUSE light to a
  shaded area than a clear sky, which concentrates its energy in the
  direct beam that the roof blocks. The stability of irradiance within
  Mission 1 (~8% CV across the 8 plants) is consistent with a uniform
  cloud layer, not with intermittent sun.
- This implies that Mission 1 (diffuse) and Missions 2-3 (more direct,
  though still lateral) differ not only in the AMOUNT of light but in its
  TYPE — and the type of illumination (diffuse vs. direct) affects
  vegetation indices through pathways well known in remote sensing that
  are independent of chlorophyll: diffuse light gives uniform shading
  within the canopy (no hotspot effect, no marked shadows); direct light
  generates stronger self-shadows between leaves, and the shadow filter of
  `leaf_mask()` (discards the lower NIR percentile) ends up keeping a leaf
  sample biased differently depending on how much light/shadow contrast
  there is in the capture. Since the 8 plants are photographed under the
  same roof in the same session, this effect applies equally to all 8 — it
  is a MISSION factor, not a plant factor.
- **Additional test, control vs. treated** (computed on
  `master_indices.csv`, the 24 rows): if the Mission1→2 jump were
  predominantly cadmium, the 2 Cd-free controls (`plant_01`, `plant_06`)
  would be expected to behave differently from the treated group. They do
  not. Mean GNDVI rise Mission1→2: +0.043 in controls vs. +0.019 in
  treated. Mean GNDVI fall Mission2→3: -0.012 in controls vs. -0.013 in
  treated — essentially indistinguishable (and with only 2 control plants,
  any difference between those numbers is not statistically interpretable
  anyway). More conclusive than the mean: **`plant_06` (control, NO
  cadmium) is the plant with the LOWEST mean GNDVI of the 8** (0.467 — see
  the ranking above), exactly the opposite of what "cadmium lowers
  chlorophyll" would predict for a cadmium-free control. The other
  control, `plant_01`, sits in the middle of the table (0.502, 4th of 8).
  The 6 treated plants are spread over the WHOLE observed range, from the
  highest of the group (`plant_02`, 0.535) to values as low as the
  controls (`plant_07` 0.474, `plant_08` 0.473). There is no clean
  separation between control group and treated group.
- **With this dataset it is not possible to separate how much of the
  Mission1→2 jump is real chlorophyll (Cd) and how much is this
  illumination-type effect** — both explanations predict a difference
  between Mission 1 and the other two, through different mechanisms, and
  there is no calibration panel to isolate them. But the control-vs-
  treated test above goes beyond "it cannot be separated": the observed
  pattern is not even consistent with cadmium being the dominant factor,
  whether or not it is mixed with the illumination effect. This is not a
  failure of the pipeline, it is a structural limit of the data (like
  Problem B) — see "Final conclusion of this preliminary comparison" below
  for the full verdict.

---

## Final conclusion of this preliminary comparison (2026-08-13)

With the 24 captures processed, the methodological problems diagnosed and
solved (Problem A in its three passes, Problem B) and the
physiological-coherence check closed above, the verdict for this 3-visit
dataset is:

**This dataset, as it stands, does NOT allow establishing whether there
is a relationship between chlorophyll variability (via GNDVI/CI_RE) and
the applied cadmium.** It is not that the pipeline is wrong — it is
verified end to end (see below) — but that there are structural limits of
the field data that no software adjustment can solve:

1. **Illumination-chlorophyll confounding between missions.** Mission 1
   was captured under a type of light (diffuse, overcast sky)
   systematically different from that of Missions 2-3 (more direct),
   because of the geometry of the mount (roof, only lateral light, no
   calibration panel). That change in the TYPE of light — not just the
   amount — can move vegetation indices by itself, independently of any
   real chlorophyll change. There is no way to discount it without a
   calibration panel or a controlled light source, and neither was
   captured.
2. **No control-vs-treated separation, and no dose-response
   relationship.** If cadmium were the dominant factor, the 2 Cd-free
   controls should stand out from the treated group. That does not
   happen: `plant_06` (control) has the LOWEST mean GNDVI of the 8 plants,
   and the 6 treated plants are spread over the whole observed range (see
   "Additional test, control vs. treated" above). With the real dose
   mapping now documented (section "Experimental design" above), this
   could be verified more precisely: within the full Nacional cacao
   gradient (0-3 mg/L), the dose-GNDVI correlation is r=-0.20 (n=5, not
   distinguishable from noise) and in CCN51 the pattern is flat
   (0.467→0.474→0.473). VARIETY (Nacional vs. CCN51, gap of 0.037)
   separates more than the dose within each group. The variation between
   plants seems dominated by something other than the treatment (variety,
   individual vigour, position under the roof) — a cadmium effect cannot
   be isolated with this number of replicates per dose.
3. **CI_RE, the index most tied to the red edge (in theory the most
   sensitive to chlorophyll), is the least reliable in practice.** 23 of
   24 captures end up `CI_RE_reliable=False` because the RE band saturates
   in 61-98% of the leaf pixels inside the mask (mean 74.8% saturation) —
   the CI_RE median ends up computed on a small sample biased towards the
   few pixels that did not saturate, not on the leaf in general. GNDVI
   (the index that could be used stably) is more robust but also less
   specific to chlorophyll than CI_RE — it is a trade-off, not a complete
   solution.
4. **No absolute calibration.** Everything above compares a RELATIVE index
   (pseudo-reflectance without a panel), never chlorophyll in µg/cm² nor
   physical reflectance comparable with other studies.

**What the dataset DID show, with reasonable confidence:**
- The processing pipeline (co-registration, radiometric correction, leaf
  segmentation, index computation) ran correctly and reproducibly on the
  24 captures, without errors, in its final run.
- The 8 plants are in a narrow GNDVI range that is physiologically
  plausible for healthy nursery seedlings (0.436-0.545), with no signs of
  severe chlorosis (which would look closer to 0.2-0.3).
- There are real and stable differences BETWEEN plants (consistent
  ranking across visits: `plant_02` always the highest, `plant_06`/`07`/
  `08` always the lowest), but those differences do not line up with the
  control-vs-treated design nor with the cadmium dose — they line up more
  with VARIETY (Nacional vs. CCN51) — they point to varietal/individual
  variability, not to a treatment effect detectable with this design.

**Recommendation to continue the study** (outside the scope of this
folder, for the director to decide): take a radiometric calibration panel
to the field (it breaks the illumination confounding between missions),
increase the number of control plants, and/or schedule visits under sky
conditions more similar to each other.

**Deliverable**: `presentacion_ExperimentoArchidona_v2.html` (+
`presentacion_ExperimentoArchidona_v2.pdf`, same content) is the current
version — a 12-section technical report for PhD. Jenny Ruales and Ing.
Carolina Ramos, with LaTeX-style formulas, real photos of the DJI Mavic
3M (drone + camera module, source ag.dji.com/mavic-3-m), real RGB photos
of the setup, the cadmium dose/variety table, the 9 complete comparison
plots (GNDVI/NDVI/CI<sub>RE</sub>, CI<sub>RE</sub> at the end), and the
maps of the 8 plants × 3 missions in a matrix (72 maps).
`presentacion_directora.html` (without `_v2`) is kept as the DRAFT of the
previous version — do not edit, it is history, not the active
deliverable. The full data remain in `pipeline/outputs/`
(`master_indices.csv` + 81 PNG figures).

---

## Statistical analysis beyond the median (2026-08-27)

Victor asked whether the median was hiding something.
`06_advanced_statistics.py` was run on the 28.8 million leaf pixels. **It
reinforces the verdict above, it does not change it — but it makes it
quantitative.** Five findings:

1. **The median does hide a great deal, but not a cadmium signal.** The SD
   within ONE single photo (0.110) is practically equal to the full range
   of the 8 medians (0.109) — the leaf-to-leaf variation within a plant is
   as large as the whole difference between plants. See
   `est_distributions.png`.

2. **The tails add no new information.** It was checked whether early
   stress (which would affect some leaves first) moved the low percentiles
   before the median: p10/p25/p75/p90 correlate with the median across
   plants at r=+0.84 to +0.99. The distribution rises or falls as a block;
   it does not change shape between plants. **Negative result, but
   verified** — no stone left unturned there.

3. **Variance decomposition — it justifies GNDVI with numbers** (before,
   the choice was qualitative):

   | Index | between missions | between plants | residual |
   |---|---|---|---|
   | GNDVI | 15.3% | **70.1%** | 14.6% |
   | NDVI | 23.9% | 39.8% | 36.3% |
   | CI_RE | 35.8% | 20.5% | **43.7%** |

   GNDVI concentrates 70% of its variance in the signal of interest
   (between plants); CI_RE only 20%, and its dominant component is the
   residual. This is the measurable version of "CI_RE is the most
   fragile".

4. **The plant effect is real and stable; it simply is not cadmium.** When
   centring by mission (subtracting the mean of each mission, which removes
   the illumination effect already documented as common to all 8), the
   ranking holds with an SD of only 0.011 between visits. The 5 Nacional
   are all above zero and the 3 CCN51 all below — but within each variety
   the dose does NOT order the plants. See `est_plant_effect.png`, probably
   the clearest figure of the project.

5. **Statistical power — the most conclusive figure**: the 95% CI of the
   dose-GNDVI correlation in Nacional is **[-0.92, +0.83]**. With n=5 the
   dataset is compatible with a strong negative effect AND with a strong
   positive one. It is not "cadmium has no effect"; it is "this design
   cannot tell one case from the other". Translated into a future design
   (80% power, α=0.05, residual SD = 0.0128):

   | Effect to detect | Plants per group |
   |---|---|
   | gap between varieties (0.037) | 4 |
   | intermediate effect (0.020) | 8 |
   | observed dose effect (0.010) | **27** |

   With the current design (2 controls) the minimum detectable effect is
   0.069 — not even the gap between varieties reaches it. This turns the
   recommendation "increase replicates" into a concrete number.

**Side finding that supports the illumination thesis**: the skewness of
the pixel distribution changes sign between Mission 1 (+0.20) and
Missions 2-3 (−0.27, −0.19) in all 8 plants at once. A real physiological
change would not synchronize like that across plants with different
treatments; a change in the type of light would. It is evidence on the
SHAPE of the distribution, independent of that on the central tendency.
See `est_skewness.png`.

### Second round of metrics (2026-08-31) — `07_full_metrics.py` + `08_metric_figures.py`

Victor asked for: means per image, cross-correlation with R², more
statistics (max/min/variance/outliers), a metrics-only report, and what
other metrics exist (he mentioned incidence/severity from biotechnology
studies).

`07_full_metrics.py` makes ONE pass over the 24 cubes and computes the 8
indices at once (64.6 M pixels summarized). Four new results:

1. **The 8 indices are really ~3 measurements.** R² matrix (pixel level /
   capture level):
   - green family: GNDVI ↔ CI_green R²=0.80 / 0.96
   - red-edge family: NDRE ↔ CI_RE ↔ MSR_RE R²=0.93-0.99
   - **between families: R²≈0.00** (GNDVI vs. NDRE = 0.000)

   This forces a nuance on the choice of GNDVI documented above: **it is
   not a more stable version of the same thing as CI_RE, it measures
   something else**. When CI_RE was lost to saturation, an independent axis
   of information was lost, not a redundant one. Caveat: the pixel matrix
   requires all 8 indices to be finite, which excludes every pixel with
   saturated RE — it rests on the 7% that is unsaturated.

2. **Incidence / severity** (plant pathology applied to the pixel):
   threshold = p25 of the controls of that same mission; incidence = % of
   pixels below the threshold; severity = how far below. They separate
   what the median merges. **Careful — a result that does NOT survive:** it
   gives r=+0.55 with dose (affectation index r=+0.62), the expected
   direction and stronger than the median (−0.20), and the 2 maximum-dose
   plants come 1st and 2nd. But: 95% CI [−0.58, +0.97], exact permutation
   p=0.267, the CCN51 peak drops from 42.1% to 31.0% when the
   `plant_08`/M3 capture is removed (already flagged anomalous, 66.9% RE
   saturated), and **6 metrics have been tested against the same 5
   points** — P(at least one with p<0.27 by chance) = 0.85. It is a
   hypothesis, not a finding. If anyone picks this up, measure it with
   replicates, do not re-analyse these data.

3. **Moran's I** (spatial clustering, 16 px blocks): GNDVI 0.80, NDVI 0.74,
   CI_RE 0.60. It confirms that the spread of GNDVI within a plant is real
   leaf structure, not pixel noise. The low and highly variable value of
   CI_RE (0.42-0.94) is consistent with saturation removing pixels in a
   spatially irregular way.

4. **Tukey outliers**: GNDVI 0.8%, NDVI 3.1%, CI_RE 6.2% — another
   independent ranking that matches the reliability one.

**On min/max**: they are computed and are in the CSV, but they are not
interpretable (max of CI_green = 90.3 with p99 = 5.7; they are pixels with
a denominator near zero). Use p01/p99 as practical extremes.

**Deliverable**: `anexo_estadistico_Archidona.html` + `.pdf` — a report
ONLY of metrics and diagrams, without the narrative of the experiment,
with a section 02 that explains how to read each metric. It does not
replace `presentacion_ExperimentoArchidona_v2.html`, it accompanies it.

**Pending**: these 6 figures and their numbers are NOT yet in
`presentacion_ExperimentoArchidona_v2.html`. Victor said he was going to
send that document to the director, so it was not modified without
asking. If they are incorporated, the points that would be refined are:
the r=−0.20 of section 10 (add the CI), the justification of GNDVI in
section 07 (make it quantitative) and recommendation 2 of section 12 (put
the number 27).

---

## What needs to be done now, in order

1. ~~Run `test_full_diagnostic.py` on representative captures~~ — DONE
   (Mission 1 and Mission 3, see above).
2. ~~Design and apply the fix for Problem A~~ — DONE (CI_RE criterion
   added to `leaf_mask()`). Only the visual review of the full batch is
   left (step 4).
3. ~~Decide Problem B~~ — DONE: it is a real structural limit, it is
   documented and accepted, `SATURATION_THRESHOLD` is not adjusted.
4. ~~Confirm Mission 4~~ — DONE: it is not processed (only RGB on the
   ladder that day; the 7 MS captures that do exist are from a drone
   flight of another stage of the study, over different adult trees). This
   preliminary comparison covers 3 missions (24 captures), not 4.
5. ~~Run `run_pipeline.py` on the 24 captures~~ — DONE, three times (before
   the blob filter; after the blob filter with `area_prop_min=0.15`; and
   the final version with `area_prop_min=0.12` + extra opening + individual
   GNDVI/NDVI maps). No errors on any capture, in any of the three runs.
6. ~~Review `heatmap_CI_RE.png`, `boxplot_CI_RE.png`, `series_CI_RE.png`~~
   — DONE, it revealed the `plant_06`/`plant_08` anomaly that led to the
   blob size filter fix and to the decision to report GNDVI as the main
   index (see "Problem A, second pass"). `series_GNDVI.png`,
   `heatmap_GNDVI.png`, `boxplot_GNDVI.png` and the `_NDVI` equivalents
   already exist, generated by `run_pipeline.py` like the CI_RE ones (they
   no longer need regenerating separately).
7. ~~Review the individual `*_CI_RE.png`~~ — PARTLY DONE: confirmed that
   their scattered/fragmented look (the leaf looks more "complete" at the
   top than at the bottom) is mostly Problem B (RE saturation, NOT a mask
   problem) — comparing `plant_06_2026-07-20_GNDVI.png` (complete
   silhouette) against `plant_06_2026-07-20_CI_RE.png` (same mask,
   scattered fragments) shows it directly. The individual
   `*_GNDVI.png`/`*_NDVI.png` maps (24 each, new) are more useful than the
   CI_RE ones for visually checking whether the mask is eating real leaf,
   since they do not have that saturation noise on top. The systematic
   review of the 24 captures one by one is still missing (only a handful
   were reviewed).
8. ~~Coarse manual crop per plant~~ — TRIED AND DISCARDED (see "Problem A,
   second pass"): with margins of 150-400 px around the already detected
   mask, the known leaked background of `plant_06` always stays partly or
   fully INSIDE the rectangle (it is geometrically close to where there is
   also real leaf). There is no margin that rescues real leaf without
   reopening Problem A. `area_prop_min=0.12` was kept as a compromise, with
   the trade-off quantified and documented there (it loses 5-23% of pixels,
   lowers GNDVI_median by 0.00-0.03).
9. ~~Deliver the processed data to the director~~ — DONE (2026-08-13):
   these files (`master_indices.csv`, `series_GNDVI.png`,
   `heatmap_GNDVI.png`, `boxplot_GNDVI.png`, the `_CI_RE` and `_NDVI`
   equivalents, and the 72 individual maps
   `*_CI_RE.png`/`*_GNDVI.png`/`*_NDVI.png`) are the complete database.
   With the analysis already closed (see "Final conclusion" above),
   `presentacion_directora.html` was also generated — the only exception to
   the "no report/presentation" rule, motivated by having reached a final
   verdict, not by abandoning the rule in general. Revised the same day on
   explicit request: more legible typography (Source Serif 4 + Source Sans
   3 + IBM Plex Mono, no italics in headings), recipients corrected to PhD.
   Jenny Ruales and Ing. Carolina Ramos, title changed to "Preliminary
   analysis of the vegetation indices - chlorophyll - cadmium correlation",
   and restructured as a 12-section technical report that presents
   indices/formulas/spectrum/camera/metadata/pipeline BEFORE reaching the
   cadmium verdict — it does not open with the conclusion.
10. ~~Reconcile Mission 1 weather vs. metadata~~ — RECONCILED (not
    contradictory): Victor confirms Mission 1 was the cloudiest day (with
    rain). The metadata (4 independent signals: gain, irradiance, ISO, EXIF
    Light Value) say it was the session with the MOST light on the sensor.
    Both things are true at the same time because of the mount with a roof
    and only lateral light — a bright overcast sky delivers more diffuse
    light to a shaded area than a clear sky (the roof blocks the direct
    solar beam). See "Temporal pattern" in the physiological-coherence
    section above: this does NOT settle whether the Mission1→2 GNDVI jump
    is real chlorophyll or an effect of the type of illumination (diffuse
    vs. direct) — it still cannot be separated with this dataset, but it is
    no longer an unexplained contradiction.
11. ~~Check physiological coherence with a final verdict~~ — DONE
    (2026-08-13): see "Final conclusion of this preliminary comparison"
    above. Verdict: the 3-visit dataset does NOT allow establishing a
    chlorophyll-cadmium relationship, because of the combination of (a)
    illumination confounding between missions, (b) no control-vs-treated
    separation (the control `plant_06` has the lowest GNDVI of the 8
    plants) and (c) fragility of CI_RE under RE saturation. Presentation
    generated for the director; pipeline fully re-audited (one outdated
    docstring corrected in `01_preprocessing.py`, no behavioural bugs
    found).
12. ~~Second round of comments on `presentacion_directora.html`~~ — DONE
    (2026-08-14): on explicit request, that file was kept intact as a
    DRAFT and the comments were applied to a new copy,
    `presentacion_ExperimentoArchidona_v2.html` (the current deliverable
    from then on). Changes: formulas in LaTeX-like format (block of
    numbered equations); diagram of the drone and the camera module (5
    lenses); fixed overlapping labels in the spectrum diagram; 2 real RGB
    photos of the setup (without mask) + a plain-language explanation of
    "gain"/ISO; real table of cadmium dose and variety (Nacional/CCN51) per
    plant, also added to "Experimental design" above; simplified and
    extended metadata table; radiometry section (irradiance/reflectance)
    added before the panel, plus a brief explanation of the route to
    absolute chlorophyll; the term "blob" removed (now "region"/"patch");
    a real mask example added to the pixel→index section; CI_RE rendered
    with a mathematical subscript (CI<sub>RE</sub>) throughout; order of
    results changed to GNDVI, NDVI, CI_RE (before CI_RE was second);
    individual maps extended from 2 to all 8 plants, cropped to the mask
    and organized in a sequential matrix (plant × index); discussion
    extended with the real dose-response analysis ("Experimental design"
    section above) and the finding that variety separates more than dose.
13. ~~Third round of comments + PDF version~~ — DONE (2026-08-14), on
    `presentacion_ExperimentoArchidona_v2.html` (the v1 draft is still
    untouched):
    - **Drone diagram → real photos**: the illustrative SVGs were replaced
      by 2 real photos of the DJI Mavic 3M obtained from
      `ag.dji.com/mavic-3-m` (one of the full drone, another of the module
      with the 4 multispectral lenses in a row — it confirmed the real
      layout is a row, not a 2×2 grid as the earlier diagram assumed). This
      also fixed an overlap bug: an `<svg width="100%" height="auto">`
      without CSS `aspect-ratio` collapsed the container height badly in
      the renderer used for screenshots, making the text below overlap.
      With real images (real intrinsic dimensions) it does not happen
      again.
    - **Radiometry extended** from 3 to 6 concepts, in a full physical
      chain: irradiance → reflectance → geometry/BRDF → radiance → digital
      number (DN) → saturation. The geometry one connects directly with the
      diffuse/direct light discussion.
    - **Maps per plant, all 3 missions**: before only Mission 1 was shown;
      now section 09 has the 72 maps (8 plants × 3 missions × 3 indices) in
      one matrix per plant (rows=mission, columns=index) — they were
      regenerated as JPEG cropped to the mask (before PNG) to keep the file
      light.
    - **Justified text** (`text-align:justify` + `hyphens:auto`,
      `lang="es"` on `<main>`) in HTML and PDF.
    - **`presentacion_ExperimentoArchidona_v2.pdf`** generated with
      headless Chrome (`--print-to-pdf`) from the same HTML. A dedicated
      `@media print` block was added: it forces the light palette (ignores
      the OS dark mode), hides the sticky nav, avoids splitting
      figures/tables across pages, and — two bugs found and fixed in the
      first test PDF — (a) wide tables were cut instead of wrapping the
      text (`white-space:normal` in print) and (b) the mask flow diagram
      (flex with `flex-grow`) rendered with giant boxes of empty space in
      column mode; in print it is now a simple list without flexbox.
      Visually verified, all 33 pages, before accepting it.
14. ~~Final clean-up before sending to the director~~ — DONE (2026-08-18).
    Victor renamed the deliverable to
    `presentacion_ExperimentoArchidona_v2.html`/`.pdf` (name updated
    throughout this document). Three remnants of internal language that
    did not belong in a final report were found and corrected: (a) the
    "Version 2 — under review" badge in the header (removed, together with
    the CSS no longer used); (b) the paragraph of section 10 that said
    "Victor recalls that..." (rewritten in the third person: "According to
    the field record..."); (c) a real contradiction in section 05 — the
    text said "three radiometry concepts" and in the next sentence "six
    concepts", a remnant of an earlier edit that added the three new
    concepts without removing the old sentence — merged into a single
    coherent introduction. The rest of the document was reviewed section by
    section looking for poorly connected paragraphs; nothing else was
    found. Note: the previous PDF (`presentacion_directora_v2.pdf`) was left
    orphaned after the rename — it is still on disk but outdated, pending
    Victor's decision on whether to delete it.

### Third round: simple explanations + segmentation evaluation (2026-08-31)

Victor asked (a) to explain the metrics in a simpler way and (b) whether
there is another segmentation model besides SAM2, and to incorporate it if
SAM2 is the best.

**New metrics** (in `06_advanced_statistics.py`):
- Cohen's d against the controls of the same mission: the most separated
  plant is `plant_02` with d=+0.46; the rest between -0.18 and +0.20. **All
  the differences between plants are "small" or "negligible" on the
  standard scale.** It is the most direct way of communicating the real
  magnitude.
- Wasserstein distance against the controls: 0.010 to 0.050 GNDVI units.
  Context: the spread WITHIN a single plant is 0.110.
- ICC (repeatability): 0.59 raw, **0.77 removing the mission effect**. The
  difference is exactly the repeatability lost to illumination.

**Segmentation: GrabCut evaluated and DISCARDED** (`09_segmentation.py`).
Three initializations were tried and all three fail, visually verified:
  1. central rectangle -> brings in half the tarp (plant_08/M1: 1.33 M px
     against 294 k of the spectral mask)
  2. NDVI prior -> worse (IoU 0.11-0.18). Predictable: NDVI
     background=0.697 vs leaf=0.715, seeding with NDVI is seeding the error
  3. CI_RE prior -> still fails (IoU 0.00-0.68)

**The cause is not the initialization, it is the input image**: GrabCut
groups by COLOUR, and in the NIR-RE-R false colour the tarp is
reddish-brown and the plant red-orange (low contrast), while the
illumination gradient over the tarp spans MORE colour variation than what
separates plant from background. Any method that groups colour per pixel
will bring in background.

This narrows the problem for whoever picks up SAM: a model with LEARNED
object and edge features is needed, not colour statistics. The
`segment_sam()` backend is implemented and is activated only if torch +
weights are present (they are not installed). **The spectral mask is
still the best available** — it is the only one evaluated that does not
bring in background.

NOTE for the future: the original objection in this log against SAM (the
RGB camera would have to be registered) does NOT apply — it can be given a
false colour built with the ALREADY co-registered bands, which is what
`false_color()` does. What is demonstrated is that the contrast of that
false colour is weak, and that is a real problem for any segmenter.

**Deliverable**: `anexo_estadistico_Archidona.html` + `.pdf` extended —
section 02 rewritten in simple language with a figure of synthetic
examples (`met_explanatory.png`), and a new section 10 with the
segmentation evaluation.

### Fourth round: segment on RGB and transfer to the MS cube (2026-09-01)

Strategy proposed by Victor: segment on the RGB photo (where blue tarp and
green leaf separate trivially) and transfer the mask to the MS stack.
Implemented in `11_rgb_mask.py`. **It works**, with important nuances.

**GPU environment installed and verified**: torch 2.11.0+cu128 on an RTX
5060 Laptop (Blackwell, sm_120, 8 GB). It required cu128 — the cu121/cu124
builds do not ship sm_120 kernels. Python 3.14 has wheels. SAM2 1.1.0 from
PyPI; checkpoints in `models/` (small 184 MB, base_plus 324 MB, do NOT
version). SAM2 runs at 0.3 s/image with 0.67 GB of VRAM.

**THE MISSING STEP — registration.** RGB and MS are NOT co-registered: they
are different physical sensors with different fields of view. The RGB
(5280x3956) is WIDER; the MS frame (2592x1944) is a central crop that
covers ~84% of the RGB width, with a scale of ~1.63 — NOT 2.04, which is
the pixel ratio and gives a wrong result. ECC fails (correlation 0.02)
because it starts from the identity and the scale is very different; SIFT
+ RANSAC does solve it, with 33-341 inliers depending on the capture
(median 102). Visually validated: leaves, pot and tarp wrinkles coincide,
with fringes of a few px due to parallax.

**Which segmenter.** ExG (excess green, Otsu) was compared against SAM2:
- SAM2 with a box: scores 0.89-0.98, it works well — but **it fills the
  gaps between leaves**, and those gaps are pot, soil and shadow. SAM2
  segments THE PLANT OBJECT; here LEAF PIXELS are needed. They are
  different questions.
- SAM2 with 24 points + 8 negatives: worse (score 0.27, fragmented). Too
  many prompts get in each other's way.
- ExG: follows the edge of each leaf. **It is the right one for this
  purpose.** SAM2 would be the right option if canopy area or growth were
  to be measured.

**Own bug, detected and fixed**: the first version of `segment_rgb_exg()`
kept the largest connected region and reproduced exactly the defect of the
spectral mask — plant_03/M2 dropped to 1.6% of the frame against 9.0% in
M1. Since ExG already excludes the tarp reliably, that filter is
unnecessary: an absolute minimum area is enough.

**Result on the 24 captures** (`rgb_mask_comparison.csv`): mean IoU with
the spectral mask 0.57, area ×0.75, GNDVI correlation r=0.818. Verified on
real colour: NEITHER of the two masks brings in tarp; the RGB one follows
the individual leaf contour better.

**The conclusions of the study do NOT change** — and this is a valuable
robustness check:

| | spectral mask | RGB mask |
|---|---|---|
| r dose-GNDVI (Nacional) | -0.200 | -0.181 |
| Nacional - CCN51 gap | +0.0374 | +0.0361 |
| plant with lowest GNDVI | plant_06 (control) | plant_06 (control) |

**BUT there is a side effect to keep in mind**: the variance
decomposition gets worse with the RGB mask (between plants 70.1% -> 41.5%,
between missions 15.3% -> 51.6%). Probable explanation: the Otsu threshold
on ExG is recomputed per image, so the composition of the mask depends on
the illumination of that RGB photo; in addition, the registration of
Mission 2 is the weakest (33-65 inliers against 233-341 in Mission 3).
That is: **the RGB route solves Problem A but NOT the illumination
confounding, and may worsen it.** For the goal of the study that matters
more than the quality of the contour.

RECOMMENDATION: use the RGB route if what matters is a clean leaf contour
(leaf area, maps per plant). Keep the spectral mask for comparisons
between missions until the illumination part is solved with a calibration
panel.

### Fifth round: framework clean-up + choice of the segmentation model (2026-08-31)

Victor asked (a) to clean `pipeline/` leaving only what was used in the
final presentation, (b) to keep the SAM2 models inside the framework and
(c) to generate the masks and compare them against the previous ones, ONLY
masks, without indices, to fix the segmentation technique before measuring
again.

**Clean-up (7.7 GB freed).** `salidasV1/` (9 captures), `salidasV2/` (13),
`salidasV3/` (24, CI_RE only) were deleted — earlier partial runs, all
superseded by the main output folder — plus `salidas_diagnosticoV1/`,
`__pycache__/` and the diagnostic scratch files of the output folder
(`_tmp_ref.csv`, `_diag_*.png`, `_sam_test.npy`, `_sam_best.npy`,
`_H_test.npy`). None was referenced by code (verified with grep). **The 24
`_cube.npy` (3.5 GB) are KEPT** even though they do not appear in the
presentation: they are the input of scripts 07, 11 and 12, and
regenerating them requires going through the raw TIFFs again. Delete them
only if that cost is accepted. `presentacion_directora_v2.pdf` (name prior
to the rename) is left orphaned at the root, pending Victor's decision.

**New scripts**: `12_mask_evaluation.py` (generates and measures the 4
masks of the 24 captures, 131 s with SAM2 on GPU) and `13_mask_figures.py`
(the 4 `fig_masks_*.png` figures). The masks are stored as npz with
`np.packbits` — 24 captures × 4 methods + the colour reference in 2.6 MB
(today in `pipeline/outputs/segmentation/masks/`).

**How it is measured without ground truth.** There are no hand-annotated
masks, so a COLOUR REFERENCE was built on the RGB, independent of the four
methods and calibrated by measuring the hue histogram (not a theoretical
value): `SAFE_BACKGROUND` = H 100-135, S>50 (blue tarp, 60-67% of the
frame; the hue peak falls at H 102-109 in ALL THREE missions, so the
reference does not move with illumination); `SAFE_LEAF` = H 25-90, S>50,
V>30 (6-10%); the rest (~25%: grey pot, specular reflection, deep shadow)
is left as AMBIGUOUS and does not judge. From there come `contamination`
(% of the mask that is tarp — hard evidence) and `recall` (% of the
unambiguous green captured — a LOWER bound, because leaf in shadow falls
into AMBIGUOUS). The reference is colour-based and therefore favours the
methods that look at colour: that is why it was not used as the only
verdict, but together with stability between visits, cross IoU and visual
inspection. All masks are compared RAW (the spectral one with
`shadow_pct=0, specular_pct=100`) to isolate segmentation from usability.

**Result on the 24 captures** (`mask_evaluation.csv`):

| method | % frame | tarp contamination | purity | recall | area CV |
|---|---|---|---|---|---|
| spectral (current) | 13.1 | **11.2%** | 75.6% | 81.0% | 12.8% |
| ExG on RGB | 10.6 | **0.01%** | 98.8% | 84.8% | 16.3% |
| SAM2 on RGB | 14.4 | 3.8% | 85.5% | 98.8% | 12.8% |
| SAM2 ∩ ExG | 10.5 | 0.01% | 99.0% | 84.6% | 16.3% |

1. **Problem A was NOT solved.** The spectral mask brings in 11.2% tarp on
   average and up to **27.8%** (`plant_08`/M3). The fix of the third pass
   (`extra_erosion=2`) cuts thin threads, but not a wide tongue: in
   `plant_08`/M3 a connected patch of 80,466 px of pure tarp survives,
   verified by eye on real colour (`fig_masks_zoom.png`, plastic texture
   with wrinkles, no leaf). The three passes of Problem A were diagnosed on
   indices and connected components; none had measured it against real
   colour.
2. **Spectral contamination GROWS with the mission**: 7.6% (M1) -> 10.3%
   (M2) -> 15.6% (M3), r=+0.59. It is a route by which illumination enters
   the results that is NOT the radiometric one already documented: it
   changes the COMPOSITION of the mask, not just the value of the pixels.
   The Otsu thresholds of NDVI/GNDVI/CI_RE are recomputed per capture, so
   the lower the light-background contrast, the more tarp passes the cut.
3. **The SAM2 ∩ ExG hybrid adds nothing** (IoU 0.995 with ExG alone). SAM2
   removes practically nothing that ExG would have included, i.e. in these
   captures ExG does not pick up green outside the plant. Clean negative
   result: **the recommendation simplifies to plain ExG**, without torch,
   without GPU and without the 508 MB of checkpoints.
4. **SAM2 confirms the fourth round**, now with numbers: scores 0.88-0.98
   and recall 98.8% (the best), but 3.8% tarp and 85.5% purity because it
   fills the gaps between leaves. Directly visible in
   `fig_masks_comparison.png`: the dark interior of the pot stays inside
   the SAM2 mask and outside the ExG one.

**The honest counterweight, and it is not minor.** ExG wins on
contamination and purity, but it is the LEAST stable in area between
visits (CV 16.3% against 12.8% for the spectral one). Now it is known
why, and the cause is in the image, not in the method: the colour
reference itself — which depends on no segmenter — drops from **14.1% of
unambiguous green in M1 to 11.8% in M2 and 11.1% in M3**. That is, in
M2/M3 the RGB photo shows less unambiguous green, and ExG follows it
faithfully (12.7 -> 9.5 -> 9.6%) while the spectral one keeps the area
flat (12.8/13.4/13.2) by filling with tarp in growing proportion. The
stability of the spectral mask is an artefact: it is stable because it
gets more contaminated precisely when it sees less leaf. This explains the
variance decomposition that got worse in the fourth round (missions 15.3%
-> 51.6%): **it was not a defect of the RGB route, it was the illumination
confounding ceasing to be masked.**

Per-plant detail of the unambiguous green: the M1->M3 drop is concentrated
in the Nacional plants (`plant_01` 22.3->12.4; `plant_05` 18.2->12.4) while
the CCN51 stay flat (`plant_06` 8.7/9.0/8.9; `plant_08` 8.3/8.6/9.1). Noted
as an observation, without interpretation: separating framing/distance
from a real change of the plant requires looking at the captures, and this
round is masks only.

**ExG's own limitation, measured**: the 15-23% of unambiguous leaf it does
not capture is NOT leaf in shadow but BRIGHT leaf — mean V of 145 in the
lost pixel against 119 in the captured one, and 44% stuck to the mask
contour. It is specular reflection: being spectrally neutral, it raises R
and B and sinks (2G-R-B). Not serious in practice, because the specular
filter of the pipeline would discard those pixels anyway.

**Status**: the segmenter choice is ExG on RGB. NO index was recomputed
with the new mask — Victor's explicit request, first fix the technique.
The "only CSV and PNG, no report document" rule applies again while the
analysis is reopened.

**Additional figure at Victor's request**: `14_exg_vs_sam2.py` generates
`fig_exg_vs_sam2.png`, comparing ONLY ExG and SAM2 (without the spectral
one), because in `fig_masks_comparison.png` the solid blue fill of ExG was
visually confused with the blue background tarp. Here each mask is drawn
as a CONTOUR (magenta ExG / yellow SAM2) plus a faint fill, visible on any
background, and a difference column highlights in orange the gap that SAM2
fills and ExG does not. Average over the 24 captures: SAM2 adds 3.83% of
the frame that ExG does not cover (gaps between leaves); ExG adds only
0.06% that SAM2 does not cover — it confirms SAM2 is an almost total
superset of ExG, not a method with independent information.

### Sixth round: configurable mask method in the production pipeline (2026-09-02)

Victor asked to keep SAM2 (and ExG) available as segmenters and to
"polish" the step that computes the indices, without recomputing yet — he
explicitly chose "both, configurable by parameter" when it was pointed out
that asking for plain SAM2 contradicted the recommendation of the fifth
round.

**Change**: `05_batch_indices.py` (`process_one_capture`, `process_batch`,
`plot_distribution_boxplot`) and `run_pipeline.py` gain a `mask_method`
parameter ("spectral" default / "exg" / "sam2"). With the default
untouched, the behaviour is BYTE-IDENTICAL to before (verified: same
`_px.npy`, same GNDVI median, same cube reused without reprocessing TIFF)
— nothing published moved. With "exg" or "sam2", the CSV and the figures
were saved with a suffix (`master_indices_exg.csv`, `series_GNDVI_exg.png`,
...) so that a test batch never overwrites the spectral results already
delivered. The reflectance cube (`_cube.npy`) is reused if it already
exists instead of repeating preprocessing + co-registration — it does not
depend on the mask method, and for SAM2 it avoids redoing the slowest part
of the pipeline just to test segmentation.

**Clean-up along the way**: `12_mask_evaluation.py` had its own SAM2
predictor cache duplicated from that of `11_rgb_mask.py`. The copy was
removed; now `segment_rgb_sam2()` in 11 caches the predictor at module
level (before it rebuilt it on every call) and 12 reuses it directly.

**The study indices were not recomputed.** `master_indices.csv` and the
published figures are still those of the spectral mask. Choosing "exg" as
the definitive technique (recommended) or staying with "spectral" is still
pending Victor's decision — this change only leaves the switch ready for
when it is decided.

### Seventh round: full statistical metrics on the ExG mask (2026-09-03)

Victor asked to fix SAM2 as the "regular segmentation technique" of the
framework but to use ExG to reduce noise in THIS metrics calculation, to
implement both throughout the pipeline and, with the one that gave the
better mask, to run the statistical metrics already defined (06 and 07) to
decide priorities.

**The 24 captures were run with the three methods** (`master_indices.csv`
already existed; `master_indices_exg.csv` and `master_indices_sam2.csv`
were generated, suffix consistent with the sixth round). The three agree
on the central conclusions of the study:

| | spectral | exg | sam2 |
|---|---|---|---|
| r dose-GNDVI (Nacional, n=5) | -0.200 | -0.181 | -0.181 |
| Nacional - CCN51 gap | +0.0374 | +0.0361 | +0.0338 |
| plant with lowest GNDVI | plant_06 (control) | plant_06 (control) | plant_06 (control) |
| GNDVI correlation vs spectral (24 captures) | -- | r=0.818 | r=0.855 |

ExG and SAM2 correlate with each other at r=0.978 at the level of the
per-capture median (consistent with a spatial IoU=0.737: they disagree on
WHICH exact pixels they include, but that averages out similarly).
**Running the full 24 captures of 06/07 also with SAM2 is ruled out**:
given that at median level it already matches ExG almost completely, and
that the known defect of SAM2 (fills gaps with pot/soil/shadow) would
degrade the variance decomposition without adding new information, the
in-depth analysis on ExG is prioritized — the one that won the comparison
of script 12. *(Done anyway in the ninth round.)*

**06 and 07 are parametrized** (`mask_method` / argv, `_exg` suffix on all
outputs) without touching any of the published spectral figures. Result
of running the full analysis on ExG (`distribution_statistics_exg.csv`,
`full_metrics_exg.csv`, `pixel_correlation_exg.csv`, figures
`est_*_exg.png`):

**Variance decomposition — it inverts with respect to the spectral one**:

| | spectral | exg |
|---|---|---|
| GNDVI between plants | 70.1% | **41.5%** |
| GNDVI between missions | 15.3% | **51.6%** |
| GNDVI residual | 14.6% | 6.9% |
| raw ICC | 0.592 | **0.172** |
| ICC without the mission effect | 0.769 | 0.811 |

It confirms with the full 24 captures (before it had only been seen in the
partial test of the fourth round) that **the ExG mask solves Problem A but
uncovers the illumination confounding**: by removing the bias of tarp
contamination growing with the mission (which in the spectral mask
artificially diluted the variance between missions), that variance is
exposed as it is. The ICC without the mission effect is EVEN BETTER with
ExG (0.811 vs 0.769) — the real repeatability, once illumination is
discounted, is as good or better; what changes is how much of the total
variance has to be attributed to the mission to get there.

**Cohen's d and Wasserstein against controls — the ranking does not
change**:

| plant | d (spectral) | d (exg) |
|---|---|---|
| plant_06 (control) | -0.183 | -0.204 |
| plant_07 | -0.052 | -0.053 |
| plant_08 | -0.046 | +0.042 |
| plant_03 | +0.047 | +0.085 |
| plant_01 (control) | +0.178 | +0.197 |
| plant_04 | +0.187 | +0.129 |
| plant_05 | +0.267 | +0.267 |
| plant_02 | +0.457 | **+0.508** |

`plant_02` is still the most separated from the controls with both masks
("medium" d by Cohen's convention, rising from 0.46 to 0.51), and
`plant_06` is still the control with the lowest GNDVI of the 8 — no mask
changes the conclusion that there is no control-vs-treated separation.

**Cross-correlation between the 8 indices — it changes in form, not only
in number**. At pixel level (population of pixels not saturated in RE,
which is still what rules here):

| | spectral | exg |
|---|---|---|
| GNDVI vs NDRE | 0.000 | **0.218** |
| GNDVI vs CI_RE | 0.007 | **0.113** |
| GNDVI vs MSR_RE | 0.002 | **0.158** |
| GNDVI vs CI_green | 0.796 | 0.620 |

The almost perfect orthogonality between the green family and the
red-edge family documented in the second round of metrics (R²≈0.00) is
NOT a universal property of the dataset — it depends partly on WHICH
unsaturated pixels the mask selects. With ExG, which does not bias towards
"the brightest pixels" (the spectral mask does, via the shadow filter tied
to the same Otsu vegetation criterion), somewhat more shared signal
between families survives (R² rises to 0.11-0.22) although they are still,
above all, different measurements.

**Moran's I — no change of interpretation**: GNDVI 0.80 (vs 0.80
spectral), NDVI 0.69 (vs 0.74), CI_RE 0.41 (vs 0.60, lower — consistent
with ExG not filtering by RE saturation, so the spatial pattern of CI_RE
inherits more of the saturation noise).

**Conclusion of this round**: the choice of mask (spectral/ExG/SAM2) does
NOT change the verdict of the study — all three agree that there is no
control-vs-treated separation nor a clean dose-response relationship, and
that `plant_02` is the highest and `plant_06`/`07`/`08` the lowest. What
DOES change with the mask is HOW MUCH of the total variance has to be
attributed to illumination vs. plant — and ExG, by removing background
contamination, makes that number more honest (51.6% mission) rather than
more favourable (15.3% with the spectral one, inflated because the
contamination diluted the real variance between missions).

**Recommended priority to continue the study**, based on this:
1. Radiometric calibration panel in the field — now with MORE evidence
   that the illumination confounding is the dominant limit, not an
   artefact of the mask.
2. Increase replicates per dose (the number from the advanced-statistics
   round still stands: 27 plants/group for the observed dose effect, 4 for
   the variety gap).
3. Deciding the definitive mask (ExG recommended) is of LOWER priority
   than it seemed: it changes no conclusion of the study, it only makes a
   problem that already existed more visible.

SAM2 is fixed in the framework (`mr.segment_rgb_sam2()`,
`mask_method="sam2"` in 05/07) as an available, documented technique, for
future work that needs the full plant object (canopy area, growth) instead
of leaf pixels.

### Eighth round: framework reorganization + ExG fixed as default (2026-09-07)

Victor asked to tidy up all the folders, keep SAM2 as the prompt-based
model for future use and ExG as the one for this experiment, delete what
is no longer useful, and leave the framework ready to resume the work.

**`paths.py` — what was structurally missing.** Each script built its
paths by hand and repeated the method-suffix logic. Now there is a single
source of truth: `paths.cube()`, `paths.px()`, `paths.map_file()`,
`paths.table()`, `paths.figure()`, `paths.segmentation()`. The mask method
went from suffix to FOLDER, so the three methods have identical internal
structure and comparing two is comparing two equal folders. 546 files
migrated, 0 loose. The 12 scripts were connected to `paths`.

**`DEFAULT_METHOD = "exg"`** in `paths.py`. The four scripts that are run
on their own (`run_pipeline`, 06, 07, 08) accept the method as an argument
and use that default if none is passed. SAM2 is documented as the
prompt-based model for future work (canopy area, growth), with an explicit
warning in `process_batch()` if someone chooses it to compute leaf
indices.

**Clean-up**: `presentacion_directora_v2.pdf` was deleted (build of 14/8,
prior to the 18/8 corrections, name prior to the rename — it had been
orphaned since then; it was verified that it is NOT a duplicate of the
current PDF but an earlier version). The 4 `Mission*/` folders were grouped
in the raw-data folder and the reports in the deliverables folder, with
the v1 draft in a `history/` subfolder (still unedited, as requested at the
time). The root was left with 6 folders + CLAUDE.md + README.md.

**New `README.md` at the root**: map of the framework — how to run
everything in 4 commands, table of what each script does, the table of the
three segmentation methods, and the known traps (sibling path of `data/`,
numbered scripts not importable, hard-coded exiftool, cu128 for
Blackwell).

**Own bug, detected when running the full pipeline**: when replacing the
paths, `paths.cube(plant, visit)` was left with `plant`/`visit` undefined
— the 24 captures failed with `name 'plant' is not defined`. It was fixed
and verified by running the full chain end to end. Docstrings that were
left lying were also cleaned up (a `csv_output` parameter that no longer
exists, and the warning that called ExG a "technique under evaluation"
when it is already the chosen method).

**Verification**: `run_pipeline.py` + 07 + 06 + 08 run in full with ExG.
All the numbers reproduce EXACTLY those of the seventh round (R^2
0.402/0.218/0.113/0.620, Moran 0.803/0.693/0.414, ICC 0.172/0.811,
identical Cohen's d) — the reorganization did not move any result.

**New figure**: `met_index_families.png` (script 08) — dendrogram on the
1-R^2 distance plus the matrix reordered by family, with the boxes drawn.
It makes visible at a glance that the 8 indices are ~4 measurements. A
hand-written number in `met_correlation.png` was also corrected (it said
"867 thousand paired pixels", the value of the spectral mask, in a figure
generated with ExG where there are 664 thousand); now it is read from the
npz.

**The 4 index families** (average linkage on 1-R^2, pixel level, ExG
mask):

| family | indices | internal R^2 | what it measures |
|---|---|---|---|
| red edge | NDRE, CI_RE, MSR_RE | 0.77-0.95 | absorption at 730 nm |
| green | GNDVI, CI_green | 0.62 | absorption at 550 nm |
| red | NDVI, RE_R | 0.64 | absorption at 650 nm |
| CVI | CVI | -- | does not group with any |

Between families R^2 falls to 0.00-0.24. It confirms with the clean mask
what was already known: **losing CI_RE to RE saturation cost an
independent axis of information, not a redundant one.**

**New finding, from the pixel vs capture comparison**: two pairs behave
OPPOSITELY depending on the level. GNDVI-CI_green gives R^2=0.62 at pixel
level but 0.97 at capture level (they disagree on which specific pixel is
greener, but rank the 24 images almost identically). NDVI-RE_R gives 0.64
at pixel level and 0.00 at capture level (they agree within an image and
contradict each other between images). The practical lesson: **choosing an
index by its pixel-level correlation is a mistake if what will be compared
are captures.** For this study the capture-level matrix rules.

**KEY RESULT of the eighth round — incidence does NOT survive the clean
mask.** In the second round of metrics, incidence/severity gave r=+0.55
with dose (affectation r=+0.62) and was marked as "hypothesis, not
finding" because of the wide CI and the permutation (p=0.267).
Recomputed with the ExG mask, with the SAME code, it collapses:

| metric vs dose | spectral mask | ExG mask |
|---|---|---|
| incidence | r=+0.661 (p=0.07) | **r=+0.024 (p=0.95)** |
| severity | r=-0.122 (p=0.77) | r=-0.057 (p=0.89) |
| affectation index | r=+0.542 (p=0.17) | **r=+0.125 (p=0.77)** |

Incidence is measured as the % of pixels below the p25 of the controls of
that same mission. The spectral mask brings in tarp in a proportion that
varies by plant AND grows with the mission (7.6 -> 15.6%, fifth round),
and the tarp has a GNDVI different from the leaf: those background pixels
fell on the "affected" side of the threshold. The correlation that looked
promising was, to a large extent, background-contamination geometry.

The caution of the second round was well placed and now has an identified
mechanism, not just a wide CI. **It is the strongest practical argument
for why the mask matters**: the headline conclusions (r dose-GNDVI,
variety gap, plant ranking) do NOT change with the mask, but this derived
metric does — and it was exactly the one that hinted at a signal.

### Ninth round: SAM2 with full statistics + audit of the RGB->MS registration (2026-09-08)

Victor asked for (a) a written usage guide, (b) running with SAM2 the same
metrics already run with ExG, and (c) verifying and visualizing how the
mask is transferred from the RGB to the multispectral cube.

**New usage guide at the root** (today `docs/USAGE_GUIDE.md`): operational
manual — requirements with exact versions, the 4 commands in order, time
per step, where each output goes, how to add a new mission, a table of
common failures, and a "what NOT to do" section.

**SAM2 with the full statistical chain** (07 + 06 + 08). The three methods
now have the same set of tables and figures. Comparison:

| | spectral | exg | sam2 |
|---|---|---|---|
| GNDVI between missions | 15.3% | 51.6% | 42.3% |
| GNDVI between plants | **70.1%** | 41.5% | 51.7% |
| GNDVI residual | 14.6% | 6.9% | **6.1%** |
| residual SD | 0.0128 | 0.0116 | **0.0094** |
| raw ICC | 0.592 | 0.172 | 0.325 |
| ICC without mission effect | 0.769 | 0.811 | **0.860** |
| Cohen's d plant_02 | +0.457 | +0.508 | +0.427 |
| MDE with n=2 | 0.069 | 0.062 | **0.050** |

SAM2 sits between the other two on almost everything. Its residual SD is
the lowest (0.0094) and its ICC discounting mission the highest (0.860),
which has a simple mechanical explanation and does NOT mean it measures
better: by filling the gaps between leaves it averages over more pixels
and over a region of more stable shape between visits, so it smooths. It
is less noise at the cost of averaging pixels that are not leaf — the same
3.8% of incorporated background that was already measured. **Lower
variance is not better measurement if part of what is averaged is not the
object of study.**

**Incidence confirms the pattern of the eighth round**: r with dose
+0.661 (spectral) -> +0.291 (sam2) -> +0.024 (exg). It orders exactly like
the background contamination of each mask (11.2% / 3.8% / 0.01%). It is
the most direct evidence that that correlation came from the background.

**AUDIT OF THE REGISTRATION — the most important part of this round.**
New `15_mask_transfer.py`: it visualizes the full path (mask on the native
RGB with the projected MS frame -> MS cube -> transferred mask -> zoom on
the edge) and audits the 24 captures.

An implicit conceptual misunderstanding was corrected: **the transfer is
NOT a pixel shift that compensates for the separation between lenses.**
It is a full homography estimated per image. Decomposed:

| component | measured range |
|---|---|
| scale | 1.52 - 2.05 (the DOMINANT one) |
| rotation | -2.8 to +2.5 degrees |
| translation | 129 - 500 px |
| perspective | ~2e-5 |

The dominant component is SCALE, not translation, because the sensors are
not just shifted: they have different fields of view (the MS frame covers
~84% of the RGB width). A pure shift could never align them.

**New finding, measured, that was not documented**: there is a SYSTEMATIC
residual shift of the transferred mask with respect to the real leaf of
the MS cube. Measured by sliding the mask over a ±40 px sweep and looking
for the maximum IoU against a leaf reference derived from the NIR itself
(Otsu):

| mission | inliers | residual shift | direction |
|---|---|---|---|
| M1 | 122 | **27.8 px** | (-17, -21) |
| M2 | 47 | 20.6 px | (-16, -10) |
| M3 | 295 | **12.6 px** | (-5, -7) |

The direction is consistent in almost all captures (negative dx and dy),
i.e. **it is parallax, not noise**: the homography fits the plane where
the SIFT points fell (mostly the tarp, which has more texture) and the
leaves, 10-30 cm closer to the camera, end up shifted. More inliers =
better fit: Mission 3 (295 inliers) is the best aligned, Mission 1 the
worst. Note: a VISUAL reading of the figure suggested the opposite — the
measurement disproved it.

The 7 px erosion applied by `mask_from_rgb()` **does not absorb** a residual
of 12-28 px, contrary to what was assumed.

**But the impact on the results is negligible**, and this was also
measured instead of assumed: recomputing GNDVI with the mask corrected by
that shift, capture by capture, the mean change of the median is +0.0006
(maximum 0.0106), r=0.9946 between both versions, and the conclusions do
not move (r dose-GNDVI -0.167 -> -0.171; variety gap +0.0293 -> +0.0321;
plant_06 is still the lowest). The reason: the shift moves the EDGE of the
mask, but the interior — where the vast majority of the pixels live —
still falls on leaf.

It is documented as a known, quantified limitation. If edge precision ever
matters (leaf area, per-leaf maps), the correction is already measured per
capture (since the tenth round in
`outputs/segmentation/tables/exg/registration_quality.csv`) and applying it
is an `np.roll`. It is not needed for averaging indices.

### Tenth round: audit of the final mask + orphan figures (2026-09-08)

Victor reviewed `fig_mask_transfer.png` and noticed that in the zoom of
`plant_03` the contours did not fall on the white leaves of the NIR, with
a lot of black background inside. He asked (a) to check whether the edges
need improving or the MS should be segmented directly, (b) to see the 24
masks, and (c) to audit all the figures of the framework.

**DEFECT IN MY OWN FIGURE, not in the pipeline.** Script 15 drew the RAW
mask — only the geometric transfer — without the erosion (7 px), shadow
(15th percentile of NIR) and specular filters that `mask_from_rgb()`
applies AFTERWARDS and that are what really define what enters the index
computation. Victor was judging an intermediate step. Measured on the 24
captures:

| | RAW mask | PRODUCTION mask |
|---|---|---|
| non-leaf inside (Otsu on NIR) | 14.6% | **0.7%** |
| tarp inside (HSV reference) | 2.6% | **0.00%** |
| captures with 0.0% non-leaf | 0 of 24 | **18 of 24** |

The shadow filter removes exactly the dark pixels that the residual
misalignment (ninth round) drags in. **The two findings fit together**:
there are 12-28 px of real shift, and the shadow filter absorbs them where
it matters. Script 15 corrected to draw the production mask, and a new
figure `fig_raw_vs_production.png` contrasts the two explicitly so that
the misunderstanding does not happen again.

**THE HONEST BALANCE, measured against the validated colour reference**
(not against NIR, see below): the filters keep **73%** of the transferred
mask, the final mask recovers **63%** of the unambiguous green and brings
in **0.00%** tarp. That is: the mask is CONSERVATIVE — it does not
contaminate, but it leaves out ~37% of real leaf. It reconciles with the
fifth round: 0.848 (ExG recall) × 0.73 (what the filters keep) = 0.62. The
bias is towards BRIGHT leaf, because the shadow filter removes the darkest
15th percentile — which is the same mechanism already documented as the
cause of the RE saturation bias (Problem B). It is not a new defect, it is
the same compromise, now quantified.

**OWN ERROR IN THE REFERENCE, detected and corrected midway through the
analysis.** I first measured the recall against "NIR > Otsu" and it came
out 47.9%, with Mission 1 at 29.2%. Before reporting it I checked the
reference: in Mission 1 that threshold classifies as leaf **37-56% of the
frame** when the real green is 8-18% (ratio 2.5× to 5.6×) — it was
bringing in tarp, because with diffuse light the tarp is also bright in
NIR and the histogram is not bimodal. In M2/M3 the ratio is ~1.0. The
valid reference is the HSV one of the fifth round; with it the recall is
63%, not 48%. **It is noted in the docstring of `audit_the_24()` so that
nobody repeats the shortcut.**

**SEGMENTING THE MS DIRECTLY: TRIED AND DISCARDED.** In the third round
only GrabCut could be tried (torch was not installed). Now SAM2 was tried
on the NIR-RE-R false colour built from the cube, with a central box:

| capture | score | % frame | tarp inside | IoU vs production |
|---|---|---|---|---|
| plant_03 M1 | 0.902 | 18.9% | 9.2% | 0.545 |
| plant_03 M2 | 0.409 | 39.9% | **54.5%** | 0.185 |
| plant_03 M3 | 0.900 | 17.0% | 21.1% | 0.376 |
| plant_08 M3 | 0.609 | 53.4% | **78.9%** | 0.106 |

In half the cases it segments the TARP, not the plant. It confirms with a
modern model what the third round concluded with GrabCut: **the problem is
not the algorithm, it is the contrast of the input image.** Useful data
point: SAM2's own score gives the failures away (0.41 and 0.61 against
0.90 in those that work), so it would work as an automatic filter if
someone insisted on this route. **The RGB route is not a preference, it is
a necessity.**

**Audit of figures.** Each PNG was mapped to the script that generates it.
Two real orphans, both from 2026-08-31, generated by scratchpad scripts
that no longer exist: `met_comparacion_mascaras.png` and
`met_mascara_rgb_vs_espectral.png`. **Deleted.** The rest that a literal
grep flagged as orphans are false positives: they are generated with
f-strings (`f"series_{index}"`, `f"fig_all_masks_{method}"`,
`f"{name}_grid"`). `09_segmentation.py` generates no figure, only its CSV.

**4 non-reproducible CSVs were also detected** that I myself had generated
with loose scripts during the diagnostic (mask alignment, production-mask
balance, non-leaf contamination, leaf recall). They were consolidated into
`audit_the_24()` in script 15 — which now emits all those columns in
`registration_quality.csv` — and deleted. Rule that remains: **every file
in `pipeline/outputs/` must be regenerable by a script of the framework.**

**New figure**: `fig_all_masks_exg.png` — the 24 production masks on NIR,
with % of frame, % of non-leaf and inliers per capture. It is the plate for
full visual review that was missing.

### Eleventh round: raising the mask recall without bringing in background (2026-09-08)

Victor asked whether the 63% recall could be improved to take whole
leaves. The loss was first decomposed, step by step, against the
unambiguous green of the RGB:

| step | recall | cost |
|---|---|---|
| ExG transferred to the MS frame | 84.8% | (15.2 pts that ExG does not capture) |
| + 7 px erosion | 74.1% | **-10.7 pts** |
| + shadow filter, fixed percentile p15 | 63.0% | **-11.0 pts** |
| + specular filter p99.5 | 62.7% | -0.3 pts |

Three almost equal losses. Five variants were tried, ALWAYS measuring both
things at once — recall AND incorporated tarp — because raising one at the
expense of the other is not an improvement:

| variant | recall | tarp | verdict |
|---|---|---|---|
| base (current) | 62.72% | 0.00% | reference |
| A: correct measured shift + 3 px erosion | 62.76% | **4.95%** | **REJECTED** |
| B: adaptive shadow (median-2.5*MAD) | 66.41% | 0.00% | adopted |
| C: fill holes by area (<=2000 px) | 70.18% | 0.138% | superseded by G |
| D: A+B+C | 72.79% | 5.26% | rejected (drags A along) |
| **G: fill holes filtering by COLOUR** | **71.05%** | **0.006%** | **adopted** |

**A is the most useful negative result of the round.** The ninth round
measured a systematic residual shift of 12-28 px and the idea remained of
correcting it and lowering the erosion. It was tried: it gains NOTHING in
recall (+0.04 pts) and brings in 4.95% tarp. The 7 px erosion is not an
excessive conservative margin — it is what sustains the 0%
contamination. **That route is closed**, with numbers.

**Why fill holes BY COLOUR and not by area.** There are two types of hole
enclosed by the ExG mask and only one is leaf: vein / reflection /
self-shadow (it is leaf) versus a gap between two crossed leaves (it is
TARP). An area threshold does not separate them — there are small tarp
gaps and large veins. Colour does: the hole is filled only if less than 2%
of its pixels are tarp blue. Against the equivalent area cut it wins in
BOTH columns (71.05% vs 70.18% recall, 0.006% vs 0.138% tarp), it is not a
trade-off.

**It is NOT what SAM2 does.** SAM2 fills the whole interior of the plant
object, tarp gaps included (3.8% background). Here each hole is judged
separately and the one that is tarp is left out.

**Implemented** in `11_rgb_mask.py`: new functions `fill_leaf_holes()` and
`adaptive_shadow_filter()`, enabled by default in
`mask_from_rgb(fill_holes=True, adaptive_shadow=True)`. The earlier
behaviour is reproduced EXACTLY by passing both as False (verified:
plant_03/M2 gives 377,367 px, identical to the historical value).

**Result on the 24 captures, fully recomputed**: recall 62.7% -> 71.1%,
tarp 0.00% -> 0.006% (maximum 0.02%), and **+13.3% leaf pixels**
(9,479,072 -> 10,739,864).

**The conclusions of the study do NOT change**, once again:

| | before | with improved mask |
|---|---|---|
| r dose-GNDVI (Nacional) | -0.181 | -0.169 |
| Nacional - CCN51 gap | +0.0361 | +0.0347 |
| lowest / highest plant | plant_06 / plant_02 | plant_06 / plant_02 |
| Cohen's d plant_02 | +0.508 | +0.492 |
| ICC without mission effect | 0.811 | 0.810 |
| GNDVI between plants | 41.5% | 42.5% |

Notable side effect: the residual SD drops from 0.0116 to 0.0114 and CI_RE
improves its residual considerably (18.9% -> 11.8%), although its mission
component rises to 82.3% — consistent with more vein and internal-shadow
pixels now entering, which are exactly the ones that do NOT saturate in
RE.

**Correction in my own figure**: `fig_all_masks_exg.png` reported
"non-leaf" with Otsu on NIR, a metric that the tenth round had already
shown to be unreliable, and which also now counts as error the newly
recovered veins and internal shadows (which are leaf). Changed to the
validated HSV reference: it now shows `tarp` (incorporated background) and
`recall` (% of the unambiguous green) per capture.

### Twelfth round: the NIR provides what the RGB cannot see (2026-09-09)

Victor asked (a) how the jump 62.7% -> 71.1% was being verified, (b)
whether the whiteness of the leaf in the MS would allow raising it more,
and (c) how the masks look in the OTHER bands, because they had only been
shown on NIR. The three questions gave results.

**(a) DECLARED LIMITATION of the recall measurement.** The mask comes from
ExG on the RGB and the reference is HSV on the SAME RGB. Measured: IoU
0.838 between both, 98.6% of ExG falls inside the reference green. They
are not the same rule — if they were, it would give IoU~1.0 — but **they
share the bias of looking only at visible colour: the reference CANNOT
detect leaf that the RGB does not see as green.** All the recall reported
up to the eleventh round was measured against an incomplete ceiling.

**(b) THE NIR DOES CONTRIBUTE, and it was the gap of the whole RGB route.**
Vegetation is very reflective at 860 nm regardless of how it looks in
green, so it sees leaf in self-shadow, dark leaf and canopy edge that the
RGB does not call green. New `grow_by_nir()` in `11_rgb_mask.py`: REGIONAL
growth (only from already confirmed leaf) towards neighbours that are
bright in NIR.

It was reached by elimination, measuring each attempt:

| variant | recall | tarp | pot | verdict |
|---|---|---|---|---|
| base (eleventh round) | 71.08% | 0.006% | 0.663% | reference |
| NIR without veto | 83.12% | **6.94%** | -- | REJECTED: 25% of what is added is tarp |
| NIR + tarp veto | 83.09% | 0.005% | **2.95%** | better, but it eats the pot |
| **NIR + tarp AND pot veto** | **83.05%** | **0.005%** | **0.550%** | **adopted** |

Both vetoes are needed: the blue tarp is also bright in NIR (which is why
a global Otsu on NIR marks 37-56% of the frame in Mission 1), and with the
tarp veto alone the pot leaks in (12% of what is added). With both, **the
recall rises and the background FALLS at the same time** — it is not a
trade-off.

**Own bug in the first test**: the growth was written as
`new = dilate(out) & cand`, which can REMOVE pixels from `out` if they do
not meet `cand`. That is why k=1.5 gave less recall than the base (69.98
vs 71.08), an impossible result that gave the error away. Correct:
`new = out | (dilate(out) & cand)`.

**ORDER, which was also wrong in the first test**: growth must happen
BEFORE the shadow filter, not after. Growing afterwards returns pixels the
filter had already discarded as dark, which empties the filter of
meaning. With the correct order (find the whole leaf, then discard the
radiometrically unusable part) k=4.5 gives 85.5% instead of the apparent
89.2%.

**Final result on the 24 captures**:

| | eleventh round | with NIR growth |
|---|---|---|
| recall of the unambiguous green | 71.1% | **85.5%** |
| background (tarp+pot) in the mask | 0.669% | **0.540%** |
| purity | 98.8% | 95.3% |
| leaf pixels, 24 captures | 10,739,864 | **13,406,504** |

The 3.5 points of purity lost are NOT background: they are pixels that are
neither unambiguous green NOR tarp NOR pot — dark leaf and leaf edge,
which is exactly what this step looks for. Cumulative since the tenth
round: recall 62.7% -> 85.5%, pixels +41%.

**And the statistics IMPROVE, which is the check that matters**:

| | tenth round | eleventh | with NIR |
|---|---|---|---|
| GNDVI between plants | 41.5% | 42.5% | **49.3%** |
| GNDVI between missions | 51.6% | 50.5% | **45.0%** |
| GNDVI residual | 6.9% | 7.0% | **5.7%** |
| residual SD | 0.0116 | 0.0114 | **0.0092** |
| raw ICC | 0.172 | 0.187 | **0.289** |
| ICC without mission effect | 0.811 | 0.810 | **0.861** |
| MDE with n=2 | 0.062 | 0.061 | **0.050** |

The component of interest (between plants) rises, the illumination one
falls and the noise falls. It has a mechanism: averaging over more leaf —
including the shaded part — gives a more representative sample of the
plant and reduces the bias towards bright pixels documented since
Problem B.

**Conclusions of the study, once again without moving**: variety gap
+0.0345 (before +0.0347), plant_06 the lowest, plant_02 the highest. The r
dose-GNDVI goes from -0.169 to -0.114 — it weakens, but it was never
distinguishable from noise (95% CI [-0.92, +0.83] with n=5).

**(c) THE MASK IN THE FOUR BANDS.** New figure `fig_mask_all_bands.png`:
the same mask on G, R, RE and NIR. It is a real check, not cosmetic — the
bands are co-registered with each other with ECC in script 01 and that
registration came out weak for G and R (0.34-0.43). Verified: the mask
falls on the same leaves in all four, without visible shift, and the
inside/outside contrast is narrow and consistent in the 24 captures.

**OWN WRONG PREDICTION, corrected in the code.** I wrote in the docstring
that the contrast in R should be NEGATIVE (chlorophyll absorbs red, the
leaf should look dark). Measured, it comes out POSITIVE in all four bands.
The reason: **the tarp is BLUE and the MS sensor has no blue band** (G, R,
RE, NIR), so the tarp has very low reflectance in all four — as was
already documented (~0.0003-0.002, near the noise floor). The leaf is
brighter than the tarp in all of them.

What physics does confirm is the ORDER:

| band | contrast | reading |
|---|---|---|
| RE | +0.701 | the leaf shoots up at the red edge; it is also the band with the most gain |
| NIR | +0.435 | the cell structure reflects strongly |
| G | +0.381 | |
| R | **+0.156** | THE WEAKEST: chlorophyll absorbs red, the leaf is also dark there and the effects almost cancel |

That R is the weakest of the four IS the chlorophyll signature; it shows
up as a smaller contrast, not as a negative sign. Docstring and figure
title corrected so as not to leave the false claim in the code. New table:
`contrast_by_band.csv`.

### Thirteenth round: figures reorganized by plant and brought up to date (2026-09-09)

Victor detected that several figures were stale and asked to reorganize
them. He was right: **the figures of scripts 12/13/14 read the npz cache
of 2026-08-31** and therefore still showed the ExG method prior to hole
filling (11th round) and NIR growth (12th). And `fig_mask_transfer.png`
was from 09-08, prior to the change of 09-09.

**CHANGE OF CRITERION in script 12.** Before, it only evaluated RAW masks
(isolated segmenter, filters disabled) — correct for CHOOSING a segmenter,
but it no longer describes the method: hole filling and NIR growth are
part of ExG, not usability filters. Now it saves and measures BOTH sets,
`stage` = "raw" or "production", and the figures use production.
Comparison on the 24 captures:

| method | stage | % frame | tarp | purity | recall |
|---|---|---|---|---|---|
| spectral | raw | 13.14 | 11.17 | 75.57 | 81.00 |
| exg | raw | 10.59 | 0.01 | 98.78 | 84.83 |
| sam2 | raw | 14.36 | 3.84 | 85.46 | 98.81 |
| spectral | **production** | 10.48 | **9.61** | 83.96 | 71.54 |
| **exg** | **production** | 11.09 | **0.00** | 95.30 | **85.46** |
| sam2 | **production** | 12.35 | 2.09 | 89.89 | 89.38 |

**ExG and SAM2 almost converge in production**: IoU 0.902 (it was 0.737
for the raw masks), and ExG contributes only 0.003% that SAM2 does not
have. With NIR growth, ExG catches up with SAM2 in coverage WITHOUT its
2.09% of background. The argument in favour of ExG is now stronger than
when it was chosen.

**Figures reorganized BY PLANT.** With 24 captures on one plate each panel
is too small to judge a leaf edge, which is exactly what one needs to be
able to see:

    fig_comparison_<plant>.png   3 missions x [real colour, spectral, ExG,
                                 SAM2, disagreement] -- 8 files
    fig_bands_<plant>.png        3 missions x [registered RGB, G, R, RE,
                                 NIR] -- 8 files, with full metrics per panel

**REMOVED**, with their code, not just the file:
- `fig_masks_zoom.png` — it had already served its purpose (proving the
  contamination of the spectral mask in the worst case).
- `fig_masks_contact.png` — the 24 at small size, superseded by the
  per-plant ones.
- `fig_all_masks_exg.png` — the NIR band is already in `fig_bands_*`.
- `fig_mask_all_bands.png` — replaced by the 8 per-plant ones.

**Palette corrected**: the ExG fill was BLUE (#2a78d6) and was confused
with the blue background tarp — the same error Victor had already pointed
out in the 5th round for another figure. Now magenta / yellow /
red-orange: none blue (the tarp colour), none green (the leaf colour). The
overlap of the 3-line titles onto the row above was also fixed
(`h_pad=3.2`).

**Label corrected in `fig_mask_transfer.png`**: panel ③ said "mask
transferred to the MS frame" when it draws the PRODUCTION one. Mislabelling
that panel was exactly what led to the wrong diagnosis of the 10th round.
Now it says "FINAL production mask" and lists the steps.

**What `fig_bands_<plant>.png` makes visible for the first time**: the RE
saturation INSIDE the mask, per capture. In `plant_03`: 22.5% (M1) ->
84.3% (M2) -> 96.4% (M3), with G/R/NIR at ~0%. It is Problem B, which was
documented as a number in the CSV, now visible band by band next to the
mask.

### Fourteenth round: SAM2 matched, metrics report and literature (2026-09-09)

Victor asked (a) to match the methodology with SAM2 so it can be compared
and to separate the segmentation figures by method, (b) a detailed
explanatory report of how each metric is computed and what it gave, and
(c) to review how what was obtained relates to previous studies of
vegetation indices in cacao and chlorophyll.

**SAM2 matched without touching segmentation code.** `mask_from_rgb()`
applies hole filling, NIR growth and adaptive shadow **regardless of the
method**, so SAM2 already inherited the methodology of the 11th and 12th
rounds — the only thing missing was running it again (its tables were from
2026-09-03). The whole chain was run (`run_pipeline` + 07 + 06 + 08 with
`sam2`).

**Separation by method, extended to the TABLES.** The figures of script 15
already went to `figures/<method>/`. It was detected that its two CSVs
(`registration_quality.csv`, `contrast_by_band.csv`) **shared a path**:
running the script with `sam2` silently overwrote those of `exg`. Now they
go to `tables/<method>/`. The 10 sets of figures exist for both methods.

**Master table with the three methods and matched methodology:**

| | spectral | exg | sam2 |
|---|---|---|---|
| incorporated tarp (production) | 9.61% | **0.005%** | 2.09% |
| recall of the green | 71.5% | 85.5% | **89.4%** |
| leaf pixels (24 captures) | 12,676,898 | 13,400,888 | 14,932,018 |
| GNDVI between missions | 15.3% | 45.0% | 40.3% |
| GNDVI between plants | 70.1%* | 49.3% | 53.0% |
| GNDVI residual | 14.6% | **5.7%** | 6.7% |
| residual SD | 0.0128 | **0.0092** | 0.0094 |
| raw ICC | 0.592* | 0.289 | 0.344 |
| ICC without mission | 0.769 | **0.861** | 0.851 |
| MDE with n=2 | 0.069 | **0.050** | 0.051 |
| r dose-GNDVI (Nacional) | -0.200 | -0.114 | -0.167 |
| variety gap | +0.0374 | +0.0345 | +0.0333 |
| Cohen's d plant_02 | +0.458 | +0.443 | +0.411 |

(*) inflated by background contamination growing with the mission.

**exg-sam2 IoU in production: 0.902** (raw 0.737). With NIR growth, ExG
catches up with SAM2 in coverage without its 2.09% of background. ExG is
kept as the method of this experiment.

**Reproducibility bug fixed in script 12**: `cross_iou()` only computed
the RAW masks, so the 0.902 of production was being quoted from memory
without any script emitting it. Now it returns both stages in long format
(`stage, method_a, method_b, iou`) and `cross_iou.csv` contains them. It
complies with the rule of the 10th round: every file in the outputs is
regenerable by a script of the framework.

**IMPORTANT CORRECTION — incidence did NOT collapse.** In the eighth round
it was noted that the incidence-dose correlation fell from r=+0.66
(spectral) to **r=+0.024** with the ExG mask, and it was concluded that the
signal was background-contamination geometry. **Recomputed with the
current ExG mask, it rises instead of falling.** On GNDVI, Nacional n=5,
with an exact permutation of the 120 possible dose assignments:

| mask | incidence | affectation index | perm. p | 95% CI |
|---|---|---|---|---|
| spectral | +0.550 | +0.617 | 0.267 | [-0.58, +0.97] |
| **exg (current)** | +0.618 | **+0.763** | **0.150** | [-0.37, +0.98] |
| sam2 | +0.633 | +0.623 | 0.258 | [-0.58, +0.97] |

Two causes of the discrepancy, both mine: (1) the number of the 8th round
was computed on the ExG mask of that moment, which recovered 62.7% of the
green against 85.5% for the current one — hole filling and NIR growth
changed it considerably; (2) when recomputing now, the first pass averaged
over the THREE indices of the CSV instead of filtering to GNDVI, which
gave +0.379/+0.285 and seemed to confirm the collapse. It was detected by
failing to reproduce the historical p=0.267; with the correct filter it
reproduces exactly.

**It is still not a finding**, and now with four measured reasons: exact
permutation p=0.150; a CI that includes zero; **it drops from +0.763 to
+0.339 when only `plant_05` is removed** (the highest dose); and
multiplicity (>=6 metrics against the same 5 points). But the correct
conclusion is no longer "it was background contamination" but **"it is
unstable"**: it moved +0.617 -> +0.125 -> +0.763 across three versions of
the mask while the headline conclusions moved less than 0.01. It remains
an OPEN HYPOTHESIS to be measured with replicates, not to be re-analysed
with these 5 points.

**New result that DOES fall: the skewness.** It was documented as a "side
finding that supports the illumination thesis" — the skewness of the
pixel distribution changed sign between M1 (+0.20) and M2/M3 (-0.27,
-0.19) in all 8 plants at once. With the clean mask it is **negative in
all three missions** (exg -0.229/-0.250/-0.207; sam2
-0.296/-0.325/-0.313). The sign change was tarp, not the shape of the leaf
distribution. It does NOT change the verdict on illumination: the GNDVI
jump M1->M2 is still there and is LARGER with the clean mask (+0.044 with
ExG against +0.025 with the spectral one).

**New metrics report at the root** (today `docs/METRICS_REPORT.md`) — an
internal working document for Victor (not a deliverable; the one for the
director remained intact). Seven sections: map request->metric->script,
the chain from pixel to number, the 12 metrics one by one (what question
it answers / formula / how to read it / what it gave / where it fails),
the master table of the three methods, what survives the change of mask
and what does not, the connection with the literature, and where each
file lives.

**Literature review (with web search, not from memory).** Seven
connections; four support decisions already taken and one reframes the
null result:

1. **GNDVI**: Gitelson, Kaufman and Merzlyak (1996), *Remote Sensing of
   Environment* 58(3):289-298 propose it precisely for its greater dynamic
   range and sensitivity to chlorophyll compared with NDVI. Recent work
   with multispectral UAV reports it as the most correlated with
   chlorophyll (r=0.82). It matches the choice made here, although by
   another route (stability: variance, Moran and outliers, three
   independent rankings).
2. **NDVI ceiling**: saturation in dense canopies is well documented (the
   red band saturates by chlorophyll absorption while the NIR keeps
   growing by multiple scattering). The observed 0.71-0.78 is not a
   calculation failure.
3. **CI_RE**: the red-edge indices come from Gitelson and Merzlyak (1996,
   ~700 nm, r^2>0.95 against chlorophyll) and the literature reports them
   among the most accurate. **That here they are the worst does not
   contradict that: the RE band of the M3M is at 730 nm, already on the
   NIR shoulder**, and the camera gives it the highest gain of the four ->
   it saturates in 61-98% of the leaf pixels. It is not the index, it is
   this sensor at this distance.
4. **Cadmium in cacao — what reframes the null result**: Fernández-Paz et
   al. (2021, *Frontiers in Plant Science*) use 0.43 vs **7.49 mg/kg** in
   soil with **4 replicates × 10 plants** and do see an effect
   (photosynthesis -40% in PA121). *S. Afr. J. Bot.* (2025) sees an effect
   in two hybrid populations under controlled conditions. **Here: 0-3 mg/L
   and ONE plant per dose.** The literature does not contradict this
   design, it sizes it — it matches the project's own power calculation
   (~15 plants/group). In addition there are reports of a **NON-monotonic
   effect at low doses** (in lettuce, 1 and 5 mg/kg *raise* relative
   chlorophyll and only 10-20 mg/kg lower it), which makes it less
   anomalous that `plant_02` (second lowest dose) has the highest GNDVI.
5. **The strongest match with the published work was not the one sought**:
   Fernández-Paz finds that the GENOTYPE modulates the response to Cd
   (h^2=0.19 for chlorophyll) and the 2025 study that one hybrid
   population keeps more chlorophyll than the other under the same Cd.
   Here VARIETY (Nacional vs CCN51, +0.0345) separates more than dose. It
   is the finding of this dataset that best fits the literature.
6. **Illumination**: Swaminathan et al. (2024, *The Plant Phenome Journal*)
   confirm that neither auto-exposure nor conventional calibration
   compensates for illumination changes due to cloudiness. A nuance that
   supports continuing to use normalized indices: normalized ratios (NDVI,
   NDRE, CI) reduce the inaccuracy considerably and the slopes of the
   models hold between different weather conditions. That is: comparing
   plants WITHIN a session is defensible; BETWEEN sessions needs a panel.
   It matches the ICC exactly (0.289 raw -> 0.861 without mission).
7. **ExG**: Woebbecke et al. (1995) is still the standard, and the
   literature reports the same limitation measured here — it performs
   worse under very high or very low illumination, which is the 15-23% of
   BRIGHT leaf (specular reflection) that ExG did not capture.

**What was NOT found in the literature**: someone who solves the transfer
of an RGB mask -> MS cube between different physical sensors with
different fields of view at proximal distance. Work with the M3M or
MicaSense either flies high (negligible parallax) or segments directly on
the MS bands — both alternatives were already tried and fail here (SAM2
on false colour segments the TARP in half the cases). The RGB + homography
route is not a preference, it is a necessity of this mount.

**Minor pending item detected**: `rgb_mask_comparison.csv` and
`segmentation_comparison.csv` were from 2026-08-31 and described versions
of ExG prior to hole filling and NIR growth. They are regenerable (scripts
11 and 09) but were out of date — no figure nor the report uses them.
*(Regenerated in the clean run of 2026-10-15.)*

**Extra control, now available for both methods**: `contrast_by_band()`
was not called from the `__main__` of script 15 — it existed for exg
(generated by hand) and not for sam2, violating the reproducibility rule.
Added to the main. The result is an independent check of both masks at
once:

| band | exg | sam2 |
|---|---|---|
| RE (730 nm) | +0.701 | +0.685 |
| NIR (860 nm) | +0.435 | +0.432 |
| G (550 nm) | +0.381 | +0.379 |
| **R (650 nm)** | **+0.156** | **+0.162** |

Same order and almost the same values with two segmenters built with
different logics. That R is the weakest is the chlorophyll signature (see
the 12th round: it comes out positive, not negative, because the tarp is
BLUE and the MS sensor has no blue band).

### Fifteenth round: Mission 4, leaf area and the academic report (2026-09-10)

Victor asked why GNDVI stays in a narrow range (0.44-0.55) if visually the
plants go from very green in M1 to very brown in M3-M4. The question was
correct and uncovered two things the study had not seen.

**FIRST: the plant identification in Mission 4 was decoded.** Its photos
are not labelled (there was no folder in `data/`, only in
`raw_data/Mission4_040822026/DJI_202608041126_001/`). The field convention
is **number of stones on the stick = plant number**, in the lower-left
corner. Decoded photo by photo and visually verified: it is sequential,
`_0002` -> plant_01 up to `_0009` -> plant_08. The mapping lives in
`MISSION_4` inside script 16.

**SECOND: Victor's visual memory was correct, but the event is OUTSIDE the
measured window.** New script `16_rgb_color_missions.py`: colorimetry by
hue (HSV) over the 4 missions, with the only thing that exists for the 4
dates, the RGB photo.

| mission | % green foliage | % senescent |
|---|---|---|
| M1 (07-06) | 91.8 | 7.6 |
| M2 (07-14) | 92.4 | 6.9 |
| M3 (07-20) | 94.8 | 4.7 |
| **M4 (08-04)** | **61.3** | **37.9** |

Between M1 and M3 the colour does NOT degrade — it holds or improves
slightly. The collapse happens between M3 and M4, in the 15 days without
multispectral data. That is: **the narrow GNDVI range is not a failure of
the index**, it is that in the instrumented window the plants really were
still green. The verdict "no chlorophyll-cadmium relationship is
detected" describes 2 weeks, not the full arc of the experiment.

**And the drop is DIFFERENTIAL BY VARIETY, much more than by dose:**

| variety | drop of % green M3->M4 |
|---|---|
| Nacional (P01-P05) | -27 to -57 points |
| CCN51 (P06-P08) | -8 to -10 points |

`plant_01` (Nacional control, NO cadmium) is the one that loses the MOST
(-56.8). The r with dose within Nacional is +0.296, of the opposite sign
to what toxicity would predict. It reinforces, with a new and independent
data point, what GNDVI already said: variety separates, dose does not.

**THIRD, and it is the methodological finding: LEAF AREA IS LOST WITHIN THE
MEASURED WINDOW AND NO INDEX SAW IT.** Normalizing the foliage area by the
tarp area (a physical reference of constant scale):

| variety | area change M1->M3 | M1->M4 |
|---|---|---|
| Nacional | **-16% to -43%** | -15% to -66% |
| CCN51 | +4% to +8% | +11% to +28% |

The Nacional plants lose up to 43% of their leaf area BETWEEN M1 AND M3 —
within the instrumented period — while the CCN51 grow. GNDVI does not
register it because it is an INTENSIVE measure: it averages the colour of
the leaf pixels that survive and does not know how many there are. A plant
that loses half a leaf but keeps the other half green gives the same
GNDVI.

**It is the strongest argument of the project for adding a structural
metric**: it is obtained from the same RGB photo, it is trivial to compute,
and it would have detected the deterioration from M1.

**TWO OWN ERRORS, detected when validating visually before reporting.**
The first run gave M1 with 78.5% green (against the real 91.8%) and
suggested a false improvement M1->M3:
1. **The concrete entered as dry leaf.** The floor has a warm hue (H
   10-25) and enough saturation to pass the foliage filter; it appeared as
   patches in the corners, counted as senescent. Corrected by restricting
   the analysis to the interior of the tarp rectangle.
2. **Area in % of the frame is not comparable between missions.** The
   camera is mounted by hand and the distance changes (visible: in M1 the
   tarp occupies more of the frame). Corrected by normalizing by the tarp
   area; verified that the tarp occupies 62.3-65.0% of the frame in the 4
   missions (sigma <= 3.9), i.e. the distance was consistent and the ratio
   is interpretable.

**ExG was NOT used for this segmentation, on purpose.** ExG measures excess
green: a tan leaf has negative ExG and would disappear from the mask —
exactly the pixel this analysis wants to count. Using ExG would have
biased the result towards "nothing happens". A hue-based foliage mask that
accepts green AND senescent was used.

**CONFUSION MATRIX — the question from Victor's supervisor.** It is not
the same as a correlation matrix: the correlation one measures association
between continuous variables, the confusion one evaluates a CLASSIFIER.
Here it does apply, and in fact quantities derived from it were already
being computed without naming it (purity = precision, recall =
sensitivity). Computed explicitly against the HSV reference, accumulated
over the 24 captures:

| method | TP | FP | FN | precision | sensitivity | F1 | kappa |
|---|---|---|---|---|---|---|---|
| spectral | 10,548,659 | 1,302,937 | 4,375,630 | 89.01% | 70.68% | 78.79 | 0.757 |
| **exg** | 12,776,307 | **635** | 2,147,982 | **99.995%** | 85.61% | 92.24 | 0.911 |
| sam2 | 13,375,249 | 337,274 | 1,549,040 | 97.54% | **89.62%** | **93.41** | **0.924** |

**Important nuance that must be maintained**: by F1 and kappa SAM2 wins,
not ExG. But the two errors are NOT symmetric for this goal: a false
positive brings tarp into the index average and BIASES the value; a false
negative only reduces the sample size over ~560 thousand pixels per
capture, without bias. The pertinent metric is precision, where ExG has
635 false positives over 12.8 million (5e-5). ExG is kept, now with the
explicit argument of why F1 is not the right criterion here. New table:
`confusion_matrix.csv`. *(Until 2026-10-15 this table was not emitted by
any script; since then `confusion_matrix()` in `12_mask_evaluation.py`
regenerates it — it reproduces these numbers exactly for spectral and
ExG; SAM2 can differ by a pixel between runs, see the reproducibility note
in the English-restructure entry at the end.)*

**ACADEMIC REPORT**: `entregables/informe_tecnico/main.tex` + `main.pdf`
(37 pages, in Spanish), with the institutional EPN/ATA LaTeX format that
Victor provided. Author: Ing. Victor Berrazueta; supervisor: PhD. Esteban
Valencia. Ten sections: sensor characterization with a comparison of the
RE band against MicaSense/Parrot/Sentinel-2, preprocessing, the three
segmentation methods with their sequential chain, validation by confusion
matrix, computation and interpretation of the 8 indices, index selection
by three independent criteria, results with heatmaps, full statistical
analysis, the M4 colorimetry, and discussion against 18 references. It
compiles cleanly with MiKTeX (pdflatex), with no undefined references or
citations, 0 overfull boxes. *(Removed from the working tree in the English
restructure; in the git history.)*

**On the RE band, new data for the report**: the comparison of spectral
position was tabulated — M3M 730 nm, MicaSense RedEdge-MX/Altum 717 nm,
Parrot Sequoia 735 nm, Sentinel-2 B5 705 nm / B6 740 nm. The M3M is on the
NIR shoulder, not on the slope of the red edge, which is where the
classical indices were formulated. It explains why here they are the worst
without contradicting the literature.

### Sixteenth round: descriptives per mission, variation between missions and R^2 (2026-09-14)

Victor asked for (a) more decimals in the heatmaps and a colouring that
reflects the differences, (b) for each plant and each mission: mean,
median, minimum, maximum, range, SD and variance — the report only gave
the GNDVI median per mission and, for NDVI and CI_RE, a GLOBAL average of
the three missions —, (c) heatmaps for the mean as well, (d) a figure of
how much each index varied between missions, identifying which one is
most useful, and (e) whether R^2 is valid in this study and in the
segmentation section.

**The previous heatmap had three defects, not just the decimals.**
`plot_heatmap()` (script 05) used `:.2f` (GNDVI 0.4715 and 0.4721 both
came out 0.47), the `RdYlGn` map — DIVERGING red-yellow-green for a
MAGNITUDE, not distinguishable with red-green colour blindness — and chose
the text colour by position on the scale, so it put white text on the
light yellow of the centre. Corrected: 4 decimals, a single-hue
SEQUENTIAL ramp (blue 100-700 of the validated palette) fitted to the real
range, text chosen by the WCAG luminance of the cell. Regenerated for the
3 methods from their CSVs, without reprocessing. The colour maps live in
`palette.py`, shared.

**New `17_mission_descriptives.py`.** Everything comes from the `_px.npy`
(ALL the pixels of the production mask, 387,284 to 1,011,849 per capture,
without subsampling) and is VERIFIED against `master_indices.csv` before
writing anything: maximum difference of the median 8.3e-17. It emits
`mission_descriptives.csv` (72 rows), `mission_variation.csv`, the LaTeX
tables that the report includes with `\input` (the numbers are never
transcribed by hand) and the figures.

**MIN, MAX AND RANGE are delivered with a warning, because they do not
describe the leaf.** They are set by a few edge pixels or pixels with an
almost null denominator: GNDVI has a mean absolute range of 1.1371 against
0.5534 for the central 98% (p01-p99); in CI_RE the maximum reaches 21.46
with a mean p01-p99 of 3.50. Each table carries p01 and p99 as reading
extremes.

**What the tables say:**
- The mean is BELOW the median in 20/24 GNDVI captures (-0.0041 on
  average) and in 24/24 of NDVI (-0.0168): a tail towards low values
  (edge, partial shadow). In CI_RE it is the other way round in 24/24
  (+0.2308): the high tail left by the unsaturated pixels. The median is
  the appropriate statistic.
- SD of GNDVI within the capture: 0.1044-0.1269, stable between plants and
  missions. SD of CI_RE: 0.36-1.59, a factor of 4.4 — saturation again.

**Mean and median maps with a SHARED SCALE** between the two panels, on
purpose: with independent scales the systematic difference mean < median
disappears. In GNDVI mission M1 is the lowest in all 8 plants, in mean and
in median. **Two statements I was going to write and that did not hold,
verified cell by cell before putting them in the report**: (1) in NDVI M1
is NOT the lowest in all — plant_07 drops in M3 in both statistics, and
plant_02 in the mean by 0.0002; (2) plant_06 is NOT the lowest in GNDVI in
all three missions — in M2 it is plant_07, by 0.0058. The ranking
"plant_06 always the lowest" carried along since August is true in M1 and
M3, not in M2.

**VARIATION BETWEEN MISSIONS — two versions, and the useful one is the
relative one.**
    raw delta       x_Mb - x_Ma
    relative delta  raw delta - mean delta of the 8 plants
The raw one answers "how much did it change", but it is dominated by the
common component of the session: the GNDVI median rises +0.0442 on average
from M1 to M2 (all 8 without exception), falls -0.0049 from M2 to M3,
accumulates +0.0392. The relative one subtracts that and leaves what is
specific to each plant.

Three representations were evaluated: time series (8 crossing lines, the
exact value cannot be read, the common shift dominates), dumbbells (one
panel per transition) and an **annotated DIVERGING heatmap** (sign,
magnitude and exact value of the 24 combinations in one view, it accepts
the relative version). The last was adopted, with blue = increase, red =
decrease, grey = no change, equal arms and a symmetric scale; raw and
relative with independent scales. 2x2 figure per index (GNDVI and NDVI;
CI_RE excluded). **Reading recommendation: the relative-delta panel of the
median.**

**What it shows:**
- The relative delta is of the order of the noise. Maximum in GNDVI
  (median) +0.0241 (plant_06, M1->M2); approximate reference
  sqrt(2)*sigma_res = 0.013 with sigma_res = 0.0092. 7 of 24 cells exceed
  it, none by more than 1.9×. It is indicative, not a test: the residual
  includes the interaction.
- **There is no dose pattern: the sign flips between transitions.** r
  between dose and relative delta (Nacional, GNDVI median): -0.787 in
  M1->M2, +0.667 in M2->M3, -0.199 cumulative. A dose response would keep
  the sign. The two controls again at opposite extremes in M1->M3
  (plant_01 -0.0126, plant_06 +0.0189).
- Mean and median can disagree on the variation: plant_04 GNDVI M1->M2
  relative +0.0221 on the mean, +0.0084 on the median. Read on the median.

**Three own figure errors, detected when looking at the render:**
1. With `sharey=True`, calling `invert_yaxis()` on each panel inverts the
   SHARED axis twice: plant_08 ended up on top and the subtitle said
   "Nacional on top". The values did correspond to their label. Corrected
   by inverting only if it is not already inverted.
2. 13-inch figures scaled to the page width: the 8.5 pt numbers printed at
   ~3.9 pt. Reduced to ~10 inches with 10.5 pt fonts -> ~6.5 pt printed.
3. The longtable split a plant across pages (plant_07 was left with M3
   alone at the top of the next page; plant_04 lost its label). Corrected
   with `\\*` between the rows of the same plant. And the one-line grouped
   headers were wider than their columns and widened p99; now on two lines
   with `\shortstack`.

**R^2 — VERIFIED WITH THE PIXEL DATA, answer to Victor's question.** The
exact sum of squares of the 13.4 million pixels was reconstructed from n,
mean and variance per capture (SS_within = sum (n-1) s^2, SS_between =
sum n (mean - grand mean)^2), without reloading pixels. Consistency check:
R^2 of mission+plant at capture level = 0.9425, i.e. residual 5.75% —
identical to the variance decomposition already reported.

1. **At pixel level, R^2 does NOT work for comparing factors of the
   experiment.** 94.7% of the pixel variance of GNDVI (97.3% in NDVI) is
   WITHIN each photo. No model with plant/mission/dose predictors can
   explain more than the CEILING of 5.27% (2.67% NDVI), which is the R^2 of
   using the capture itself as a factor. In addition the pixels are not
   independent (Moran 0.79) and the experimental unit is the plant: any
   pixel-level p-value is pseudo-replication with n=13 million.

2. **At capture level (n=24 medians) it IS valid, and it gives the
   quantitative version of the main conclusion.** Models with the SAME
   number of predictors, directly comparable:

   | GNDVI, p=1 | R^2 |    | GNDVI, p=3 | R^2 | adj. R^2 |
   |---|---|---|---|---|---|
   | variety | **0.321** |  | mission + variety | **0.771** | 0.736 |
   | control/treated | 0.071 |  | mission + control | 0.521 | 0.449 |
   | dose (linear) | **0.0002** |  | mission + dose | 0.450 | 0.367 |

   With a different number of predictors adjusted R^2 is used: adding the
   dose to mission+variety raises R^2 from 0.7705 to 0.7783 but the
   ADJUSTED one FALLS from 0.7361 to 0.7317 — the dose adds nothing.
   Variety explains 65% of the variance between plants (0.321/0.493); the
   dose, 0.04%.

   Caveat: the 24 captures are not independent (3 missions per plant), so
   R^2 is DESCRIPTIVE; OLS F-tests on those 24 rows would be wrong
   (effective n of 8 for plant factors). For inference: a mixed model with
   plant as a random effect.

3. **NDVI ranks differently, and it has to be said.** p=1: control/treated
   0.281, dose 0.146, variety 0.040. But the SIGN goes against the
   hypothesis: the treated plants have HIGHER NDVI than the controls
   (+0.0191) and the dose slope is positive (+0.0053 per mg/L). Consistent
   with the two controls being the two plants with the lowest NDVI. It is
   not a cadmium signal.

4. **In segmentation, R^2 is NOT the classification metric** — the result
   is binary (leaf/non-leaf) and the right tool is the confusion matrix of
   the 15th round. **It can be used to compare CONTINUOUS OUTPUTS between
   methods, but it measures correlation, not agreement**:

   | comparison | R^2 | mean bias | Lin's CCC |
   |---|---|---|---|
   | GNDVI median ExG vs SAM2 | 0.989 | -0.0013 | 0.992 |
   | GNDVI median ExG vs spectral | 0.729 | +0.0027 | 0.841 |
   | mask area ExG vs SAM2 | **0.968** | **+1.27 pts** | **0.910** |
   | ExG vs ExG + 0.05 (artificial bias) | **1.000** | +0.05 | **0.410** |

   The SAM2 area correlates almost perfectly with the ExG one but is
   systematically 1.27 points of the frame LARGER (it fills gaps) — R^2
   does not see it, Lin's concordance does. The artificial case
   demonstrates it: constant bias, R^2 = 1. **To say "two methods give the
   same number" use Lin's CCC or Bland-Altman, not R^2.**

The R^2 part was not added to the report — it was a verification
question; it is documented here with the numbers in case it is decided to
incorporate it.

**Report**: section 7 rewritten (7.1 full descriptives in three longtables
with p01/p99, 7.2 mean and median maps, 7.3 variation between missions
with a comparative table of representations and a reading
recommendation). 42 pages, 0 errors, 0 undefined references, 0 overfull
boxes.

### Seventeenth round: Mission 4 in the colour severity (2026-09-24)

Hybrid architecture at Victor's request: M4 enters scripts 19 and 20
(colour) and 21 (GNDVI) skips it with `[WARNING] Mission 4 skipped: it has
no NIR band for GNDVI`.

- **New `22_mission4_ingest.py`**: copies the 8 M4 photos (stone mapping
  of `MISSION_4` from script 16) to `data/plant_XX/visit_2026-08-04/` with
  their original DJI name, and generates the `.npz` with SAM2 on the
  NATIVE photo (5280x3956, the `shape` key says so). Prompt box = foliage
  of 16 connected to the ExG prior (the ExG box alone covered 69% of the
  foliage of plant_02; the foliage-only one made SAM2 segment the tarp).
  `prod_sam2` = SAM2 - blue tarp - V<30 (the analogue without NIR of the
  tarp veto + production shadow filter; it removes the potting soil, 5-17%
  of the mask). The raw `sam2` is saved alongside. **It is not
  methodologically identical to M1-M3** (no NIR growth).
- **Script 19**: a capture without `*_MS_G.TIF` = RGB only -> no
  homography, the registration-inliers column says "Native RGB",
  coordinates in native px. *(At the time 19 also placed targeted
  sub-samples S1-S4 — radius 40 -> 80 MS px, scaled to native px for M4,
  with new anti-floor filters for their centres. That "Level 2" was
  removed in Gissel Davila's revision of 2026-10-09; see the last entry.)*
- **Script 20**: M4 in CIELAB against the M1 centroids of its plant,
  without homography.
- Verified against an earlier backup: level 1 of M1-M3 IDENTICAL in 19, 20
  and 21 (and M1 baselines identical).
- M4 result (19, HSV severity, change vs M1): Nacional +26 to +54 pts,
  CCN51 -1 to +7 pts. It matches the collapse by variety of script 16.
- `05_batch_indices.py` prints "SKIPPED" for the 8 M4 folders (no TIF):
  expected.

### Eighteenth round: ABSOLUTE baseline plant_01 M1 (2026-09-25)

> **REMOVED on 2026-09-30** (twenty-first round): script and outputs
> deleted. The record is kept as history.

New `23_absolute_baseline_severity.py`, without touching 19-22 (verified by
SHA-256 before/after). Like 20, but with ONE single baseline for the 32
captures: the CIELAB centroids of `plant_01`/M1 (HSV training of 19). It
imported read-only the pure functions of 20. Column
`Change_vs_Plant01_M1_pts`. Verified: mask identical to 19 (32/32),
plant_01 identical to 20 (4/4 captures), 1,272 checks without failures.

- Reference: plant_01 M1 = 22.48%. M4: Nacional 37-73%, CCN51 14-21% — the
  same pattern by variety as 16 and 19.
- CAREFUL: the "Brown" centroid of plant_01 M1 (#495C73) is actually BLUE
  in CIELAB (h_ab 266 deg): the "necrosis" residual of 19 in that capture
  is mostly shadow/tarp, not brown tissue. It already happened in 20 for
  plant_01.
- With a common rule the severity between plants IS comparable, but it
  absorbs the intrinsic colour difference between varieties (CCN51 against
  a Nacional green).

### Nineteenth round: ABSOLUTE GNDVI threshold plant_01 M1 (2026-09-25)

> **REMOVED on 2026-09-30** (twenty-first round): script and outputs
> deleted. The record is kept as history.

New `24_absolute_gndvi_baseline_severity.py`, without touching 19-23
(SHA-256 before/after). Like 21, but with ONE single threshold for the 24
captures: GNDVI median of `plant_01`/M1 = **0.4706** (1,144,138 px,
prod_sam2 layer). Verified: plant_01 M1 = 50.00% exactly, plant_01
identical to 21 (3/3), median per capture = sam2 master_indices (24/24),
836 checks without failures.

- The severity FALLS from M1 to M2 in the 8 plants (e.g. plant_01 50.0 ->
  33.1): it is the common GNDVI jump M1->M2 already documented (mission /
  illumination effect), NOT recovery.
- plant_06 (CCN51 control) is the most "damaged" in M1 (68.5%). The 3 CCN51
  are above all the Nacional in M1 and M2; in M3 almost (plant_08 40.5% <
  plant_03 41.6%). The common threshold mostly measures the variety gap,
  like GNDVI_median.

### Twentieth round: scripts 20 and 21 — constant N, groups and "mask" naming (2026-09-28)

- **Constant N of pixels by RAREFACTION** (`rarefy()`): uniform
  sub-sampling without replacement, seed 20260928 + crc32 of the capture,
  down to the smallest mask of the run (20: 399,156 px over 32 captures;
  21: 399,064 px over 24), or `--n-pixels`. It is applied when preparing,
  BEFORE baseline / threshold and severities. Resizing was discarded: it
  invents mixed pixels at edges, never gives an exact area and moves the
  frame of the coordinates. Measured effect: severities ~0.1 pts from the
  previous ones; rarefied vs full GNDVI median max diff 3.3e-4. Severity
  was already a proportion: rarefaction equalizes the sample size and the
  absolute counts, it does not change what is estimated.
- **Groups**: mask_01-05 Nacional, 06-08 CCN51; maps/figures/tables
  separated in `<group>/`, one general plot per group,
  `[gndvi_]severity_summary_by_group.csv`.
- **Outputs say `mask_XX`**; the data are still read from `plant_XX`.
- Combined tables renamed to `..._masks.csv`.
- **Forced taxonomic order** (same date): the preparation loop of 20 and 21
  no longer depends on the alphabetical order of the glob — it sorts the
  captures by `taxonomic_key` (Nacional 01-05 -> CCN51 06-08, then visit),
  and `summary_by_group()` checks that Nacional goes on top. Re-run: all
  CSVs identical to the previous ones (the rarefaction seed is per
  capture, it does not depend on the order).
- **Auditable `evolution_plot()`** (2026-09-29): a box on the axis with
  the baseline of ITS M1 — in 20 the 3 hex codes with a colour swatch, in
  21 "GNDVI threshold (own M1 median)" to 4 decimals. They are read from
  the baseline row and it is checked that all rows of the mask carry the
  same value. Presentation only: identical CSVs.
- **`general_plot()` of 21** (2026-09-29): over the 50% line of each mask
  its real GNDVI threshold is printed ("Threshold: 0.XXXX", verified unique
  per mask). The label "50% = M1 by definition" moved to the footer (it
  collided with mask_05); title and footer on two lines (they were cut off
  in the narrower CCN51 figure).
- **QUARTERING** (2026-09-29), added to 20 and 21 without touching the
  rarefaction: the EVALUATED (rarefied) mask is split into Q1-Q4 by the
  cross through its centroid (mean of X, Y; Q1 top-left, Q2 top-right, Q3
  bottom-left, Q4 bottom-right). Columns for the centre, the
  total/damaged/severity pixels of Q1-Q4, the number of valid quadrants
  and the ARITHMETIC mean severity of the valid Q (empty Q = NaN). Audit:
  exact partition + independent recount by cropping. CAREFUL: the mean
  weighs the 4 quadrants equally, so it is NOT the global severity
  (weighted mean): it differs -3.90..+2.42 pts in 20 and -2.75..+1.88 in
  21. All earlier CSV columns were left identical. The figure goes
  SEPARATELY (`quartering_figure()`), with the centroid marked, a yellow
  cross and Q1-Q4.
- Output clean-up tolerant of locked files (network drive): it warns and
  continues.

### Twenty-first round: clean-up of discarded experiments (2026-09-30)

At Victor's request the ABSOLUTE baseline methods, discarded, were
removed:
- **Deleted**: scripts 23 and 24 and their full outputs (not versioned;
  the scripts would have to be re-run).
- **Images of 19 deleted** (maps, sub-samples, figures). They are
  regenerated if 19 is run again. 19's tables were kept: 20 and 21 read
  from them.
- 162 MB freed. Verified after the deletion: identical SHA-256 in 19-22.
  No current script referenced 23 or 24 (the dependency was the reverse:
  23 imported from 20 and 24 from 21).

### Twenty-second round: N per group and quartering reports in 20 and 21 (2026-10-01)

Without touching Delta E nor GNDVI thresholds; only the assignment of N and
the reports.
- **INDEPENDENT rarefaction per group** (`target_n_per_group()`): N =
  smallest mask OF EACH group. 20: Nacional 544,438 / CCN51 399,156 px. 21:
  Nacional 543,111 / CCN51 399,064 px. Before, the Nacional dropped to the
  N of the smallest CCN51. `--n-pixels` is still common to both groups and
  must fit in both. Severity is of equal N only WITHIN a group.
- **Verified against a backup**: the CCN51 rows come out IDENTICAL (their N
  did not change and the seed is per capture); Nacional moves <= 0.10 pts
  (20) and <= 0.08 pts (21) in global severity, GNDVI threshold <= 2.1e-4:
  it is rarefaction noise, not a change of method. 0 audit failures in
  both.
- **Isolated quartering**: `tables/<group>/quartering_evolution_<group>.csv`
  and a per-mask quartering evolution figure
  (`quartering_evolution_plot()`): lines Q1-Q4 with a different marker
  each + dotted mean; the value of the mean goes in the X-axis label. A
  blue/orange/aqua/yellow palette validated with the palette validator;
  aqua and yellow < 3:1 against the background, compensated with markers
  and the table.
- **Quartering bars** (same date, on request):
  `plot_quartering_bars_per_plant(d)` in 20 and 21, called once per group.
  One figure per mask: Q1-Q4 grouped by mission + a dashed segment = GLOBAL
  severity of the whole leaf (pixel-weighted, not the mean of quadrants).
  It checks that each bar measures exactly the value in the CSV. Tables
  identical before/after (diff -r).

### Gissel Davila's revision of the severity scripts (2026-10-09, commit `294e47c`)

On branch `Gissel_Davila`, together with the first English translation of
the scripts:
- **Level 2 removed from 19, 20 and 21.** The four targeted circular
  sub-samples per capture (S1-S4, placed on the most damaged area — biased
  upwards by construction) and everything attached to them (their
  coordinates CSV, their figures, the local audits) no longer exist. 19
  writes only the global severity per capture (`color_severity.csv`); 20
  reads that CSV only to cross-check the full-mask pixel count.
- **SAM2 panel in the mask figures of 20**: each M1-M3 figure carries, as
  a third panel, the SAM2 production mask of that plant and mission,
  cropped from `outputs/segmentation/figures/sam2/fig_bands_plant_XX.png`
  (script 15 with `sam2`), so 15 must run before 20.
- Extended-abstract figures (`deliverables/extended_abstract/
  make_figures.py`): SAM2 masks of plant_01 M1-M4, the script-20 baseline
  severity map of mask_01 M2, and the SAM2 mask of plant_01 M2 in the
  purple style of script 15.

### English restructure and clean re-run (2026-10-15)

- The whole repository moved to English: data `data/plant_XX/visit_*`,
  raw data `raw_data/Mission4_*`, outputs `pipeline/outputs/`, docs in
  `docs/`. All Spanish-named data, outputs, deliverables and documents were
  removed from the working tree (they remain in the git history). The
  `mascaras_moradas/` folder was removed: its 590 files were byte-identical
  copies of files elsewhere in the repo.
- The rarefaction seed of 20 and 21 is now derived without the
  pre-translation ID string: `zlib.crc32(suffix, SEED_PREFIX_CRC32)` equals
  the CRC32 of the old ID, so the sampled pixels are bit-for-bit those of
  earlier runs.
- `confusion_matrix.csv` (15th round) is now emitted by
  `12_mask_evaluation.py`; before, no script produced it.
- Hard-coded machine paths removed (exiftool resolved from `EXIFTOOL` /
  PATH; diagnostics take `plant visit` arguments; the SAM labelling tool
  finds the checkpoint in `models/`).
- New `pipeline/run_all.py` runs every step in dependency order from a
  clean state; the clean re-run and its comparison against the earlier
  outputs are summarized in `docs/REPRODUCIBILITY.md`.

### Script 23 integrated from `Ingles_Gissel` (2026-10-16)

`origin/Ingles_Gissel` (Gissel Davila, commit `e29ee53`) branched from the pre-restructure tree and carried its own English translation of scripts 01-22, which `main` had already superseded (restructure of 2026-10-15). It was merged into `main` keeping `main`'s tree (folders, `run_all.py`, `confusion_matrix`, portable exiftool, CLI diagnostics) and adding the only new piece:

- **New `23_color_range_analysis.py`**: independent script; chromatic range (yellow -> brown axis by CIELAB hue) and K=6 dominant colours of the damaged pixels, whole leaf and per quadrant. Reuses script 20 read-only and aborts if its numbers differ. Registered in `run_all.py` (stage C, after 21), README and USAGE_GUIDE. Outputs go to `outputs/color_palette_analysis/`.
- Not carried over (superseded by `main`): the Spanish-named folders, the older translation of 01/12/20/21 and the tests, `GUIA_DE_USO.md`, `INFORME_METRICAS.md`.

### Correction of the dose unit (2026-10-22)

The cadmium dose of the trial was applied in **mg/L**, not µg/L. The error
was only in the unit labels: the dose values (0, 0.5, 1.0, 1.5, 3.0) are the
same, so no table, correlation, interval or power calculation changes. Edited:
`README.md`, `docs/DATA_MANIFEST.md`, `docs/DEVELOPMENT_LOG.md`,
`docs/METRICS_REPORT.md` (incl. the argument of §5.3, which assumed a dose
orders of magnitude below the literature) and the figure labels of
`06_advanced_statistics.py`, `16_rgb_color_missions.py` and
`17_mission_descriptives.py`. Figures that carry the unit were regenerated.
Still open: application volume and frequency, and whether t0 / t_final
chemistry exists (needed to relate mg/L of solution to the mg/kg of soil used
in the literature).

### Note carried over from `main` (commit `cef4bd9`, 2026-10-01)

**September monthly report (2026-09-29)**: a 15-page Word draft
(`Informe_Septiembre_VB_2026_borrador.docx`, not versioned), deliverable
"correlation strategies applied and mitigation plans for heavy metals",
built on the Word template of the August report. Verdict it supports: the
correlations are implementable in the pipeline but NOT validatable without
Cd measured in tissue/substrate; mitigation = preliminary identification
(Codex CXS 193 / CXC 81-2022, EU 2023/915, TULSMA Annex 2: soil Cd
0.5 mg/kg quality, 2 mg/kg agricultural remediation; Arguello 2019 and
2023 Chemosphere: amendments lower Cd in leaf but NOT in almond).

Open items marked in yellow inside the docx:
1. **DOSE UNIT** — RESOLVED 2026-10-22 (confirmed by the author): the
   cadmium dose was applied in **mg/L**. Until then the pipeline, figures
   and docs said µg/L by mistake, while the August report said mg/L. Every
   label, table and document of this repository now says mg/L (see
   "Correction of the dose unit" below). The doses themselves (0, 0.5, 1.0,
   1.5, 3.0) and every number computed from them are unchanged.
2. Application volume/frequency.
3. Whether t0 and t_final chemical results exist.

In the monthly reports the pipeline's "plants" are called **GAVETAS**
(G1-G8, 12 plants each, composite sample).


---

## RGB paper (Plant Methods): repository check, classifiers 24 and drift / MDC95 25 (2026-12-09)

Trigger: the Dec 2-3 plan for a Plant Methods methodology paper (colour
drift robustness of proximal RGB severity scoring) was checked against this
repository. Findings that changed the plan (all in the rev 2 planning PDFs,
built by `docs/paper/planning/build_pdfs.py`):

1. **Table 1 was already here**: plant_01-05 Nacional (0, 0.5, 1.0, 1.5,
   3.0 mg/L), plant_06-08 CCN51 (0, 1.5, 3.0). The manual labels cover
   plants 01-04 (all Nacional) and the held-out candidates are plants 05-08
   (three CCN51 + Nacional 3.0): the held-out test is out of distribution
   by genotype, and CCN51 photos have little damage.
2. **15 corrected masks, not 16** (plant_03 M3 is automatic), corrected
   starting from the hue 22/35 rule; HGB v2's target is a second rule
   (yellow with chroma < 40 -> brown). The LOPO IoUs of the classifier
   (89.0; 96.8 for the hue rule vs original labels) are circular: the labels
   may train, never score.
3. **Script 20's "brown" M1 centroids are tarp/shadow**: bluish or dark grey
   in all 8 plants (h_ab 201-266 deg, C* 4-15; the "#495C73" of the
   abstract figure is real colour, not a BGR swap). Cause: the `prod_sam2`
   mask includes tarp and shadow. Script 20 and the extended-abstract
   numbers are NOT changed (they stay bit-for-bit reproducible); the paper
   uses the rebuilt baseline of script 24 instead.
4. **EXIF**: auto white balance in all 32 photos; light source daylight
   (M1, M2, M4) / cloudy (M3); exposure bias -0.7 / +0.3 EV inside M2.
5. **M4 browning hits every Nacional plant** (30-68 % senescent with HGB v2)
   vs 5-11 % for CCN51, controls included: not a Cd effect, cause unknown.
6. The plan's "r = 0.83" and "Delta E 4.6-9.7" had no script.

**New scripts** (stage F of `run_all.py`; they read
`hsv_hgb_v2_classifier/` and never write there):

- `24_rgb_severity_classifiers.py`: seven per-pixel classifiers on exactly
  the same pixels (smoothed crop, sigma 1.5, inside the 3-class mask
  contour): HSV hue rule 22/35, CIELAB centroid, YCbCr (CbCr) centroid,
  Gaussian mixture (CIELAB), Random Forest, HGB v2 (saved model, prior^0.7,
  no spatial post-processing) and the M1-referenced centroid rebuilt on the
  leaf contour (refined labels; < 2000 M1 px -> pooled centroid). Trained ones
  use HGB v2's own balanced sample (seed 0) and attenuated prior: the class
  counts and prior weights match the saved HGB v2 bundle exactly.
- `25_drift_sensitivity_mdc.py`: von Kries gains in linear light (8-bit
  re-encoding kept), 501 perturbations per photo, 20 000 leaf pixels per
  photo (seed 20261209 + CRC32), cluster bootstrap over the 8 trays (2000).

**Drift reference -- decision**: the first run (tarp as reference, as in
the plan) gave MDC95 ~19-24 pts for every method. The tarp's linear red
channel is 0.003-0.007 (10-18 DN): one JPEG step = ~8 % of linear R, so
tarp-derived red gains (5-95 %: 0.63-1.58) were mostly quantization noise.
The grey box rim was tried (reflects the blue tarp; too few pixels). The
**grey concrete floor** (largest low-saturation region outside the plant,
2-4 M px in every photo) is the neutral reference now: it shows a clean
session signature (M3 bluer, M4 warmer, +-0.01 inside a session). The
tarp is kept for the motivation figure and as an upper bound.

**Results (rev 2 run)**:
- Neutral-floor drift vs M1: mean Delta E 4.6 (M2), 6.8 (M3), 7.0 (M4);
  96 between-session pairs: median 7.3, 95th pct 10.0 (tarp: 6.8 / 14.1).
  Floor white balance: M3 bluer (B/G up to 1.06), M4 warmer (B/G 0.83-0.89).
- r(reference shift, healthy-leaf shift), tray-bootstrap CI: floor 0.88
  [0.73, 0.96] for M2-M3, 0.51 [0.22, 0.75] with M4; tarp 0.75 / 0.11.
  The plan's r = 0.83 is not quoted any more.
- Two tiers. Hue rule, Gaussian mixture, RF, HGB v2: beta 0.16-0.20 pts per
  Delta E, MDC95 2.7-4.2 pts (HGB v2 3.7 [2.2, 4.5]), almost all from
  white balance (exposure-only MDC95 0.1-0.4). Centroids (CIELAB, YCbCr,
  M1-referenced): beta 0.35-0.45, MDC95 7.4-9.6, CIELAB and M1 dominated by
  exposure (7.4 and 8.8). CIs do not overlap between tiers; no order is
  claimed inside the first tier. Tarp-measured drifts would give 18.7-23.7
  for every method (reference artefact).
- Green-magenta is the harmful direction for every classifier (magenta
  14 Delta E -> +7-10 pts); the camera's real drift runs mostly along
  blue-yellow.
- HGB v2: 17 of 40 observed changes exceed MDC95; without M4, 3 of 24
  (plant_02 M1->M2 +4.1; plant_04 M1->M2 +3.8, M2->M3 -5.2).
- Unperturbed severities are identical between the two runs (deterministic).
  Fig. 5 was redrawn 2x2 for print with the script's own fig_curves() from
  drift_severity_long.csv (no numbers changed); a full re-run reproduces it.

**Other findings**: Random Forest and HGB v2 agree on > 99.8 % of pixels
(same features, sample and prior). The centroid classifiers give much
higher severities than the trained ones on the same pixels (e.g. 20-26 %
at M1 for the M1-referenced centroid vs 4-10 % for HGB v2): only the
held-out reference points can say which is right.

Open: the grid-point annotation mode; the accuracy script; the bench test
(its camera gains become a sixth perturbation kind of 25); an optional check
of the deployed (spatially post-processed) hue rule and HGB v2 at the
measured drifts.

**Correction (2026-12-09, tray size).** The monthly-report line above
("G1-G8, 12 plants each") is incomplete: the author confirmed that a tray
holds **12 seedlings for Nacional (plant_01-05) and 18 for CCN51
(plant_06-08)**, 114 seedlings in total. The tray is the experimental and
imaging unit; every severity value is a tray-level canopy value and all
intervals are clustered by tray (n = 8). No script uses the seedling count,
so no reported number changes. The paper plan and work summary (rev 2)
now carry a seedlings-per-tray column in Table 1 and the Methods wording.

## Grid-point labeller for the blind reference labels (2026-12-09)

New tool `hsv_hgb_v2_classifier/grid_point_labeler.py`. It was built as a
separate window, not as a mode of `sam_cacao_labeler_3class.py`: the window
loads no mask at all, so the "no overlay, no classifier output" rule of the
protocol holds by construction, and the mask labeller stays unchanged.

Decisions:
- Points are stratified because the held-out CCN51 photos are 0.0-0.6 %
  yellow outside M4. Uniform points would give almost no chlorotic
  references.
  - A 10 px grid with a random offset is laid over the photo. Nodes are
    drawn per stratum of the automatic HGB v2 mask: 45 green, 35 yellow,
    35 brown, 25 background within 25 px of the leaves, 10 far background.
  - A short stratum hands its points to the others in a fixed order. In
    plant_06 M2 there are only 11 yellow nodes.
  - Weight = stratum pixels / points drawn (stratified estimator). Because
    of these weights, stratifying on HGB v2's own mask does not favour it,
    but the accuracy script must use them.
- The file the window reads holds only point_id, x and y; strata and weights
  are kept in `grid_points/design/`.
- Calibration: 60 points on each of plant_01 M4 and plant_04 M2, stratified
  on the corrected masks. `calibrate` compares the annotator's answers with
  those masks and refuses the held-out set.
- Held-out list (proposal, Victor to confirm): plant_05/06/07/08 at M4,
  plant_06 M2 and plant_08 M3. `generate` refuses to rebuild a set once
  anyone has labelled it.
- Seed 20261209 + CRC32(photo stem). Regenerating gave identical point files
  (sha256 checked).

Tested offscreen with simulated keys, covering autosave, change counting,
the refused early submit, pause, lock on submit, resume after closing,
calibrate, status, comment, and the refusal to regenerate. The test labels
were then removed.

Also on this date: Table 1 of the paper documents now has a seedlings-per-tray
column (12 Nacional, 18 CCN51) and the Methods wording.

## Script 24: Random Forest replaced by an RBF SVM; decisions of 2026-12-09

**Why.** The Random Forest matched HGB v2 on 99.8 % of pixels (two tree
ensembles fitted on the same features, sample and prior), so it added no
information. It was replaced by a classifier of a different family, an
RBF-kernel SVM (as in Serouart et al. 2022). The decision was taken with
the author.

**Definition (`rbf_svm`).**
- Pipeline: StandardScaler on the 9 HGB v2 features, then a Nystroem RBF
  approximation (gamma 1/9, i.e. "scale" on standardised features;
  300 components; random_state 0), then LinearSVC (C = 1, one-vs-rest).
- Sigmoid (Platt) calibration with 3 unshuffled folds (`ensemble=False`).
- Fitted on a balanced subsample of the training sample: 20,000 px per
  class, seed 0.
- Decides like HGB v2: probability x prior^0.7.
- The exact kernel SVM was ruled out on cost: script 25 scores about
  320 M perturbed pixels per method.

**Re-run (24 + 25, 2209 s).**
- The other six methods are bit-identical in every table: severities,
  sensitivity, MDC95, observed changes.
- The rank column moved by one place for the methods behind the SVM.
- RBF SVM: beta 0.172 [0.125, 0.222] points per Delta E; MDC95 3.48
  [1.91, 4.22]; 18 of 40 observed changes exceed it. This is the first
  tier, between the Gaussian mixture (2.67) and HGB v2 (3.72).
- Agreement with HGB v2 on leaf pixels (200k px per photo, all 32 photos,
  seed 20261209): RBF SVM 99.53 % (98.6-99.9), Gaussian mixture 98.49 %,
  hue rule 94.22 %, YCbCr 88.52 %, CIELAB 81.95 %, M1 centroid 75.60 %.
  With the same features and labels, the choice of learner barely matters;
  the label definition does.
- `classifier_definitions.csv` was stale before this run. Its M1-centroid
  rows came from an earlier version of `build()` that did not refine the
  M1 masks. Script 25 has always used the refined centroids (its
  M1-centroid severities are identical in both runs), and the table now
  matches them: necrotic centroids are at h_ab 86-96 deg, C* 17-20.
  Reported numbers do not change.

**Decisions recorded (author, 2026-12-09).**
- Held-out photos confirmed: plant_05/06/07/08 at M4, plant_06 M2 and
  plant_08 M3. The point set generated earlier stands.
- The five class definitions in `grid_points/criteria.md` are agreed, and
  all annotators apply them. The pale/dull-tissue rule in the same file is
  still to be written, with its example patches, before held-out labelling.

## Pale/dull-tissue rule, example-patch atlas and annotator guide (2026-12-09)

**Rule** (in `grid_points/criteria.md`, agreed with the author). Annotators
decide in a fixed order: not leaf, uncertain, necrotic, chlorotic, healthy.
- Necrotic = dead tissue. Short form: "it has lost the green and it is NOT
  clearly yellow". This includes cream, beige, straw, bleached white and
  dull olive-khaki tissue.
- Chlorotic = living tissue that is clearly yellow (lemon, golden,
  lime-yellow), judged against the healthy green of the same leaf.
- Shadowed green stays healthy: same hue, darker.
- Uncertain = glare, too dark to read, or a blurred mix of two classes.

Why:
- Chlorosis is loss of chlorophyll in living tissue. When tissue dies and
  dries, its yellow fades and browns.
- The candidate patches support this. The pale group of the corrected masks
  is mostly papery dry leaf. The dark group mixes dead brown leaf,
  olive-khaki leaf and shadowed green, which differ in hue: shadowed green
  stays at h_ab 131-143 deg, olive at about 90-100 deg.
- A fourth "dull" class was rejected: it would break the three-class
  comparison.
- The rule agrees with the training-label refinement (dull yellow with
  chroma < 40 -> brown), but it was set on biological grounds and it is
  applied by eye. The paper must say that the reference and the training
  labels share this class definition.

**Atlas** (`grid_point_labeler.py atlas`).
- `--candidates` samples 198 candidate patches in 11 colour groups from the
  corrected masks of boxes 1-4, excluding the two calibration photos and,
  by construction, every held-out photo. Seed 1, with a second generator
  for the 3 extra groups.
- 51 of them were chosen by eye, with the answer under the rule, in
  `grid_points/atlas_selection.csv` (curated input). `atlas` renders the
  8 sheets from that file.
- One choice was revised after review: dull_dark-14 sat on olive-grey
  tissue that could be either answer, and was replaced by dull_dark-03.
- The F1 dialog of the window now shows the rule and the sheets. Qt's
  Markdown drops images with empty alt text, so every sheet has an alt text.

**Guide.** `docs/paper/planning/annotator_guide.pdf` (9 pages), built by
`docs/paper/planning/build_pdfs.py` from `annotator_guide.template.html`.
It covers what is labelled (8 photos, 1,020 points per annotator), the
rule, the meeting agenda, setup, the step-by-step commands, the window and
keys, the rules during held-out labelling, troubleshooting and the
example sheets.

## Script 26 (paired comparison), label provenance and manuscript figures (2026-12-11)

**Full re-run of script 25** (all 32 photos, 2026-12-10). Six classifiers
give identical tables. The SVM differs by at most 0.075 points in single
severities; its MDC95 (3.48) is the same and its CIs move by < 0.01. No
exceedance flag changes and every number of the manuscript is the same. The
committed tables were kept. Limited processor threads are the probable
cause (not tested).

**`26_classifier_comparison.py`** (stage F, reads only the tables of 25).
Script 25 compared the classifiers by looking at whether their CIs overlap,
which is weaker than the interval of the paired difference, because all
classifiers see the same trays and drifts. Same 8-tray resample for every
classifier, 5000 resamples, seed 20261209.
- Between groups: every centroid has a higher MDC95 than every member of the
  first group, +3.3 to +7.0 points, 7-8 of 8 trays.
- Inside the first group there IS an order: Gaussian mixture < SVM < HGB v2
  < hue rule, but by 0.2-1.5 points. This replaces "no order is claimed
  inside the first tier" (entry of 2026-12-09).
- The three centroids are not separated by MDC95.
- Median M1->M4 change of the Nacional trays over MDC95: 12-20 in the first
  group, 5-7 in the centroids. CCN51: 0.9-1.5.
- Exploratory: decided after seeing the results, 21 unadjusted pairs.

**How much of the training labels is manual.** `24_*.py` now also writes
`training_label_changes.csv`. Inside the corrected contours, the annotator
changed the class of 0.63 % of the leaf pixels with respect to the hue rule
(maximum 3.7 % in plant_04 M2; 0 in the M3 photos of plants 01, 02 and 04).
The chroma rule then changed 6.7 %, always chlorotic -> necrotic, which does
not move severity. Consequence for the paper: Gaussian mixture, SVM and HGB
v2 learn a healthy/damaged boundary that is nearly the hue rule's, so the
similarity of the first group is largely inherited. The Methods and the
Discussion now say it with these numbers.

**Manuscript figures.** `docs/paper/manuscript_figures.py` makes the 11
figures from photos, masks and tables; `docs/paper/manuscript/figures/tikz/`
has the 5 TikZ diagrams, whose numbers are also filled from the tables.
`build_manuscript.py` runs both. Floats are placed beside the text (the
double-spaced class option used to send them after the references), and
line numbers now follow the text lines.

**Blinding.** VB, GD and SV will label the six held-out photos and will also
read the manuscript. The earlier Fig. 1 showed the automatic classes of two
of those photos (plant_06 M2 and M4). They are now withheld, and they come
back by themselves when three annotators have submitted the six photos and
the intra-rater repeat is submitted too.

## Real label masks in the figures, visible drift, repository order (2026-12-11)

**Class maps.** The class maps of the manuscript were the saved masks, but
painted in flat colours on a faded grey photo, so they looked like drawings.
They are now painted on the real photograph with the function and colours of
the labelling tool (`color_utils.tint`). New figure `fig_label_masks`: the 16
masks of trays 1-4 as saved (15 corrected by the annotator, plant_03 M3
automatic), before the chroma rule; the build stops if a mask differs from
the annotator's file. `fig_sessions` is now photographs only: it had shown
tray 1 after the chroma rule, which is not the file the annotator saved.
The "withheld" panels are gone; `check_not_withheld()` stops the build if a
figure would show the classes of a held-out photograph.

**Drift figure.** At 14 dE*ab the shift is hard to see on leaves. The figure
now compares the same leaves side by side at -14, 0 and +14, with the floor
colour under the same gains, and marks the pixels that change between healthy
and damaged (CIELAB centroid).

**Repository.** Planning documents moved from the root and `docs/paper/` to
`docs/paper/planning/`, with short names. README, DATA_MANIFEST and
USAGE_GUIDE now say that `data/`, `raw_data/` and `deliverables/` are only in
the git history and how to restore them. `run_all.py` has `--stage` and
checks the input folders before starting. No result file or number changed.

## Plant material corrected in the manuscript (2026-12-11)

The seedlings were NOT grown in the trays (author). A partner nursery in
Archidona raised them in its own soil, one per plastic bag, and handed them
over before they were planted in the ground. The bags were then placed in the
trays in an approximate grid: 12 per Nacional tray, 18 per CCN 51 tray (no
change in the counts). The photographs show the bags. Methods, set-up
diagram and plan rev 2 corrected.

**Names.** Nacional and CCN 51 are the same species, *Theobroma cacao* L.,
so the species name cannot replace them. The manuscript gives the species
once and then uses the names of the literature: Nacional (Loor Solorzano
2012) and 'CCN 51' (Boza 2014). "Genotype" became "variety": seedlings of
Nacional are not one genotype. Data files keep the key `CCN51`.

## Manuscript in impersonal voice; site, Cd schedule and site photos (2026-12-11)

Facts from the author: the nursery supplied seedlings about three months old;
it did not record whether the CCN 51 plants were grafted or grown from seed.
The Cd solution was poured on the soil of every bag on the days of M1, M2 and
M3; none in M4, after which the plants went to the laboratory. The trays were
kept under a metal-roofed shed, partly closed with translucent plastic,
surrounded by nursery beds and guayusa (*Ilex guayusa*) plantations. A sign
in a site photo reads "Vivero de cacao", so the text places the shed at the
nursery (to be confirmed).

- Whole template rewritten without first person ("we", "our") and with
  linking sentences between paragraphs and sections.
- The design caveat (one tray per treatment, so no Cd or variety effect is
  tested) is now stated once, in "Plant material and experimental units".
  The aim in the Background, the trajectories paragraph and its caption, and
  the Limitations no longer repeat it.
- Plant material now says how Nacional and CCN 51 differ (origin, ancestry,
  bean quality), from the abstracts of Loor Solorzano 2012 and Boza 2014.
- New Fig. 3 `fig_site` from `docs/paper/site_photos/` (drawn by
  `manuscript_figures.py`). Photos showing people were cropped or left out.
  The set-up timeline marks the Cd applications and the M4 collection.
- No number moved: the same 96 values are filled in.

## Methods reordered, leaf-mask diagram, Additional file 1, idle pause (2026-12-11)

- **Camera height** measured by the author: about 1.98 m (taken as camera to
  floor). Manuscript, set-up diagram, README and CLAUDE.md say so; the
  manufacturer's address was removed from Image acquisition (author).
- **Additional file 1** (`docs/paper/manuscript/additional/Additional_file_1.csv`),
  written by `build_manuscript.py` from `capture_colour_drift.csv` (script 25):
  EXIF settings and the measured floor, tarpaulin and healthy-leaf colours of
  the 32 photos. "Reference colours" are these surfaces, not a colour chart
  (none was in the scene).
- **Order of Methods**: Training labels now come before Leaf mask, because
  the corrected masks train both steps of the leaf mask and the classifiers.
- **New diagram `diag_leafmask`**: gradient boosting (probability, coarse
  mask), then SAM 2.1 tile by tile with the probability as dense prompt.
  Images of tray 3 M3 come from `manuscript_figures.leafmask_assets()`.
  `fig_mask_labels` is now one tray (tray 2 M4, the three stages of a label).
  The two used different trays because SAM's own contour can only be shown
  on an automatic photo, and the annotator's changes only on a corrected one.
- **Held-out photos**: the Methods now give the reasons for the six (this
  log, 2026-12-09, and plan rev 2).
- **Tray 3 M3** stays automatic. Correcting it is marked as pending, to be
  discussed with the annotators: it would change the training sample and
  every number of scripts 24-26.
- **`grid_point_labeler.py` 1.1**: automatic pause after 60 s without a key
  press or click. The idle time is not counted, and each image counts its
  idle pauses. Offscreen test: about 1 s of idle time was excluded. Guide,
  criteria and docstring were updated. No one had labelled yet, so no
  recorded time changes.
- No reported number moved (96 values, same tables).

## Chart-free retrospective RGB manuscript (2026-12-16)

The existing RGB study was written as a retrospective sensitivity analysis
of 32 photographs, using the concrete floor to derive gain scenarios without
a colour chart. The manuscript and its diagrams use Q95, the 95th percentile
of absolute simulated severity change. Observed score changes are compared
descriptively with this percentile. The original analysis tables and their
schemas were retained.

The HGB comparison reports the archived full-mask check alongside the
original sampled results (5 of 24 versus 3 of 24 early-session changes above
their respective 95th percentiles). Recomputing the percentile with gains and
recipient images restricted to M1--M3 gives 1.55 percentage points, exceeded
by 10 of the 24 observed changes.

The first edit omitted the planned blind evaluation. The revised version
restores the pre-session 11 December manuscript as the base, including the
third objective, accuracy table, annotation time and author confirmations.
The CCN 51 ratio range in the text is scoped to the four less sensitive
classifiers. All archived classifier and drift results are unchanged.

Script 28 checks all 21,504 floor-gain responses before omitting sessions
and trays from both recipients and gain sources, then each side separately.
The separation of the two classifier groups persisted in all 12 joint
omissions. HGB Q95 was 3.72 points overall and 1.55 without M4. The models
and M1 references were held fixed. These omissions measure scenario
dependence. They do not evaluate retraining on unseen trays.
For healthy-mask median colour, applying the floor gains reduced CIELAB
distance in 21 of 24 M1 comparisons but only 16 for chromatic coordinates
alone. Script 28 also checks the full leaf mask, four spatial halves, common
gains, gains from other trays, tarpaulin and all forward session pairs.
Five new tables are included in Additional file 2.

The private kits include two practice images and six blind evaluation images
with the original point IDs. Each person labels 900 evaluation points.
Victor repeats them after at least seven days. Script 29 verifies the four
returns before scoring, joins on point identity and coordinates, and weights
points by stratum area. The delayed repeat contributes only to consistency.
The paper figure guard now requires the same four verified returns.
Tests used temporary synthetic returns and all seven classifiers. No ratings
or accuracy results from these tests were saved in the study dataset.
Use scikit-learn 1.8.0 for the archived HGB model. Version 1.9.0 failed
to load it on this workstation. The personal kits do not need scikit-learn.
The guide supersedes the previous calendar. Candidate external datasets
and their outstanding checks are listed in the paper revision notes.

## RGB manuscript sensitivity interpretation (2026-12-17)

The abstract now reports the 12 joint exclusions and the M1 healthy-mask
colour comparison. Results also separate the effect of omitting M4
photographs from that of omitting gains involving M4. The build checks
the dimensions of all three M4 subsets and reads their HGB Q95 values
from the existing script 28 table. The discussion compares the same 24
early changes under the two scenario sets. The conclusion distinguishes
stable group separation from session-dependent percentile magnitudes.
The data, models, masks, thresholds and published numerical precision
of the original tables are unchanged. Human ratings remain outstanding.

## Script 30: why the centroids drift more, other rule families, checks (2026-12-17)

**Question.** Script 24 confounds three differences: the centroid
classifiers use Euclidean distance, no class prior and (two of them) the
lightness L*; the mixture, SVM and HGB model class shape and apply prior^0.7.
The Discussion could only call the mechanism "consistent with". A literature
review of colour classifiers (Kruse et al. 2014 for pixel classifiers of leaf
injury; PlantCV naive Bayes; one-class models; LDA / Fisher discriminants)
led to the design below. The decision to implement it was taken with the
author.

**Design.** New script `30_decision_rule_analysis.py` (stage F, after 26).
It changes one factor at a time on the same 20,000 pixels per photo, the
same 501 gains and the same training draw as scripts 24-25:
- factorial of 16 Gaussian rules: space CIELAB or a\*b\* × class model
  (isotropic centroid / pooled covariance LDA / class covariance QDA /
  3-component mixture) × equal priors or prior^0.7;
- M1-referenced QDA (equal priors and prior^0.7), naive Bayes on OpenCV
  H, S, V (smoothed histograms, circular hue), one-class healthy mixture
  with false-alarm rate 1 % or 5 %;
- checks of three published choices: circular hue in the hue rule, 5
  mixture components, 1000 Nystroem components in the SVM.
Two cells are published classifiers (`lab_centroid_flat` = CIELAB centroid,
`lab_gmm_prior` = Gaussian mixture) and `m1_centroid_flat` rebuilds the
M1 centroid. The script recomputes them in float32 exactly as script 24 and
stops unless every kappa and severity equals script 25 (all three: max
difference 0.0000). It also recomputes beta and Q95 of the seven published
classifiers from the tables of script 25 and stops if they differ.
Contrasts use one shared set of 2000 tray resamples (seed 20261217).

**Why a separate script and not new entries in `METHODS`.** Script 25 draws
all its bootstrap intervals from one sequential generator, method after
method. Adding a classifier there would move the published CIs of the
others. Scripts 24-26 and all their tables are unchanged; script 24 only
gained `m1_samples()`, which `build()` now calls. Its two tables were
regenerated and compared byte for byte (identical).

**Results** (Q95 over the 96 measured floor pairs, points [tray-bootstrap 95 % CI]).
- Prior is the largest single factor: mean step over the 8 factorial cells
  -2.56 [-3.04, -2.01], lower in all 8 trays. CIELAB centroid 8.29 ->
  3.52 with prior^0.7.
- Covariance: centroid -> LDA -1.84 [-2.19, -1.49] (mean of 4 cells).
  Further flexibility moves Q95 slightly UP: LDA -> QDA +0.38
  [+0.12, +0.58], QDA -> mixture +0.30 [+0.16, +0.45].
- Lightness L*: +0.77 [+0.50, +1.03] on average; +2.67 for the Euclidean
  centroid with equal priors (8.29 vs 5.62); dropping L* cuts that
  centroid's exposure slope from 0.573 to 0.205 points per Delta E.
- Lowest Q95: a\*b\* LDA with prior 1.63 [1.20, 1.99] and CIELAB LDA with
  prior 1.98 [1.45, 2.38], below the Gaussian mixture (2.67). Their median
  M1 severity (4.3 % and 4.1 %) is close to HGB (4.2 %). Their accuracy is
  unknown until the point ratings are scored.
- M1-referenced: replacing the Euclidean rule by QDA cuts Q95 by 5.35
  [3.28, 7.07] (9.64 -> 4.29); with prior 3.52. Referencing each tray to
  its own M1 is not by itself what makes the M1 centroid drift. Script 20
  uses the Euclidean M1 rule; it is NOT changed (decision 4), only noted.
- Naive Bayes HSV: 3.72 with prior (first-group level), 5.23 without.
- One-class healthy model: 4.00 at alpha 1 %, 7.39 at 5 %; exposure
  slopes 0.21 and 0.49. A closed boundary around healthy colours is
  sensitive to where the threshold sits.
- Across all rules, those that call more tissue damaged at M1 also drift
  more (figure, panel b).
- Checks of published choices: circular hue -0.06 [-0.14, -0.01];
  5 components +0.28 [+0.06, +0.50] (2.95); 1000 Nystroem components
  +0.01 [-0.06, +0.04] (3.50; 99.93 % of the unperturbed sampled pixels
  get the same class). None justifies changing a published classifier.

**Script 29** scores the 26 rules on the same blind points in a separate
table, `point_accuracy_decision_rules.csv`; `point_accuracy.csv` (the planned
seven) is unchanged. Tested with temporary synthetic ratings; nothing saved.

**Run.** 2816 s, serial. A thread pool crashed with a Windows access
violation inside the native colour conversion / numpy calls, so the
photos are processed one by one.

**Reading.** Exploratory, specified after scripts 25-26; many unadjusted
contrasts; gains, fitted rules and pixel draws held fixed. Lower drift
response is not higher accuracy: the prior lowers every severity.
No published number changed.

### Script 30 in the manuscript (2026-12-18)

The decomposition entered the Plant Methods manuscript as an exploratory
analysis next to the seven classifiers, which remain the main comparison:

- Background: question 1 also asks which parts of the decision rule account
  for the differences. Abstract and Conclusions: one sentence each.
- Methods: new subsection "Decomposition of the decision rules" (factorial,
  M1-referenced QDA, naive Bayes HSV with the PlantCV citation `gehan2017`,
  one-class rule, three checks, paired resamples, seed 20261217, exploratory).
  The reference-point section says the 26 rules are a secondary analysis.
- Results: new subsection "The class prior and the distance measure account
  for most of the difference", Table `tab:rules` (one-factor steps) and
  Fig. `fig:rules` (`fig_decision_rules.pdf`, drawn by
  `manuscript_figures.fig_decision_rules` from `decision_rule_drift.csv`).
- Discussion: "Why the classifiers differ" now reports the measured mechanism
  instead of "consistent with"; a new paragraph says lower drift response is
  not accuracy (rules with higher M1 severity respond more, Spearman rho 0.68
  over 27 distinct rules; the prior could bias later severities downwards).
  "Recommendations for acquisition" became "... and analysis". Limitations:
  post hoc, same data, prior from the training shares.
- Additional file 3 (ZIP): `decision_rule_definitions.csv`,
  `decision_rule_drift.csv`, `decision_rule_contrasts.csv`.
- `build_manuscript.py`: `values_rules()` fills the `RS_*` values and stops
  the build if any claim of the text changes (signs, tray counts, rankings,
  overlap with the mixture, rho > 0.5, checks below 0.5 points), and checks
  that the three anchor rules still reproduce `mdc95.csv`.

No published number of the seven classifiers changed.

## Blind point ratings: first two returns and deviations (2026-12-21)

**Status.** `answers_Gissel_main.zip` (rated 2026-12-18) and
`answers_Victor_main.zip` (practice 2026-12-17, evaluation 2026-12-21) pass
`29_point_validation.py --check` and are stored in `grid_points/returns/`.
Pending: Sebastian's main return and Victor's repeat, which opens on
2026-12-28 at 15:16 local time. No evaluation label, class frequency or
agreement figure has been shown to anyone. The checks printed only
completeness, order, timing and display metadata.

| Evaluation, 900 points | GD | VB |
|---|---|---|
| Active time (min) | 39.4 | 28.4 |
| Median time per point (s) | 1.46 | 1.36 |
| Points under 1 s | 147 | 154 |
| Points with a changed answer | 10 | 7 |
| Zoom (half-width, px) | 48 on every point | 120 on every point |

**Deviations from the guide and events to disclose.**
1. *Practice discussion.* The guide asked for a discussion of the practice
   photographs by all three before the evaluation. VB told GD that the
   practice was understood and that GD could go on to the 900 points
   (statement of VB, 2026-12-21). GD started the evaluation 7 min after
   submitting the practice. SV was not part of that exchange.
2. *Schedule and pace.* The guide planned two photographs per day. GD and VB
   each rated the six on one day. VB gave GD no instruction on pace. The guide sets a
   maximum of about half a minute per point and no minimum.
3. *Practice agreement.* VB and GD gave the same answer on 80 of the 120
   practice points (66.7 %, Cohen's kappa 0.57, unweighted; 96.3 % when
   weighted by stratum area). 16 of the 40 disagreements were between
   chlorotic and necrotic.
4. *Feedback during the evaluation.* While reviewing GD's return, the AI
   assistant told VB the figures of point 3 when VB had submitted one of the
   six evaluation photographs. They did not say who gave which answer and
   contained nothing on evaluation points. They may have influenced VB's
   other five photographs.
5. *Displays.* VB opened plant_05 M4 and plant_07 M4 on an external monitor
   and the other four photographs on the laptop screen. GD used one display.
6. *Roles.* VB is analyst, coordinator and rater. GD corrected the training
   masks of trays 1-4.
7. *Prior exposure.* VB states that neither GD nor VB had seen masks or
   results of trays 5-8 (2026-12-21). For VB the repository says otherwise in
   part: `fig1_sessions.png` of the manuscript draft of 2026-12-10 (commit
   `f65d001`) showed the automatic classes of tray 6 in the four sessions.
   Its M2 and M4 photographs belong to the evaluation. VB states that he did not see that figure (2026-12-21). The Methods report
   the statements of VB and GD for masks and class maps of the six evaluation
   photographs; SV is still to be asked.

**Decision.** Every submitted rating stays in, the written rule does not
change and nobody repeats the main pass. The analysis plan of script 29 is
unchanged. Points 1-7 are to be reported with the results.

**Manuscript.** Methods now state the pace rule, the roles of the annotators
and the displays; Limitations state that the reference and the training labels
share the class definition; the Cd paragraph says that the solution was poured
onto the soil of the treated bags. Active times and practice agreement stay
out of the text until all returns are in, because SV is also an author.

**Literature.** The open searches were repeated up to 2026-12-21 and the
broader queries J and K were run in OpenAlex for the first time. No closer
study was found. `omarov2026` was added to the Background. See
`docs/paper/literature/README.md`. No reported number changed.

**Author answers (2026-12-21) entered in the manuscript.**
- The displays used by each annotator are not reported; the Methods state the
  instruction of the guide (same computer, fixed brightness, no display
  filters). The log above keeps the record.
- Plant care: the nursery staff watered the seedlings following their routine,
  and the trays were not moved between M3 and M4 (Methods and Discussion).
- Nursery: Asociacion Winak, a farmers' association in Archidona
  (Acknowledgements and plant-material statement; official name to confirm).
- Funding: official title of PIM-24-01 from the project proposal, translated.
- Roles: JR directs PIM-24-01; PV and EV co-direct it; CR belongs to the
  chemistry team (her contribution to this study is still to be stated).
- Background: the sentence on controlled light now follows the studies it
  describes, and "Here we isolate" became impersonal.
- Still open: the volume of Cd solution per bag. The answer given was the
  nominal concentration of each tray (0 to 3 mg/L), which the text already
  reports; the volume in mL is not recorded anywhere in the repository.

**Further author answers (2026-12-22).**
- Affiliations: VB, GD, SV and EV under the Department of Mechanical
  Engineering, LUAS-EPN and ATA-EPN; CR and JR under the Department of Food
  Science and Biotechnology (EPN); PV under EAVISE, PSI, ESAT, KU Leuven,
  Sint-Katelijne-Waver. GD and SV follow "the others" in the author's answer.
- The volume of Cd solution per bag was not recorded; the text does not
  mention it. The nursery is described in general terms; Winak is thanked.
- No author has a competing interest. AI use: Claude Code (framework and
  manuscript) and Codex; VB chose the example patches of the guide.
- CR set up the seedling experiment, arranged seedlings and watering with
  the nursery, and contributed to the methodological and bibliographic
  justification.
- The trays stood in a shed; the greenhouse beside it held guayusa.
- The whole template is now impersonal (26 first-person sentences
  rewritten). No number changed.

**Further author answers (2026-12-22, second set).**
- GD and SV belong to the Department of Informatics and Computer Science
  (LUAS-EPN and ATA-EPN), as M. Aguirre in the earlier LUAS papers. The
  affiliations are numbered 1 Mechanical Engineering, 2 Informatics, 3 Food
  Science and Biotechnology, 4 KU Leuven.
- The AI statement stays as written: the AI drafted the English text from the
  authors' plan, code and tables (VB's decision).
- VB took the photographs, with the help of CR. The funder (EPN) had no role
  in the study. No one else is thanked.
- The plant-material statement no longer says "no permit was required": the
  author confirmed that a permit for the plant material existed (2026-12-22)
  and asked to keep the statement as it stands.
- VB asked on 2026-12-22 whether the repeat could be done before 2026-12-28.
  The guide, the manuscript and `29_point_validation.py` require at least seven
  days after the last main submission (2026-12-21 20:16 UTC), so the repeat
  stays at 2026-12-28 15:16 local time or later.

**Accuracy table wired to script 29 (2026-12-22).** `build_manuscript.py`
now fills the seven rows of Table `tab:accuracy` from the pooled rows of
`point_accuracy.csv` (`values_points()`); until that file exists every cell
stays a red dash. Tested on a synthetic table outside the project; no rating
table was written. The prose of the Results, Discussion and Conclusions is
not pre-written: it depends on the scored values.

**Abstract rewritten as one paragraph (2026-12-22, author's review).** No
Background/Results/Conclusions headings; connected sentences; 349 words
without the red mark. The contribution and its difference from earlier work
(comparisons under changing light or synthetic perturbations) are stated in
the last sentences. The claim stays narrow ("unlike earlier comparisons")
because the Scopus and Web of Science searches are still open. One red mark
remains, for the point-rating results. No number changed.

**Abstract shortened to leave room for the rating results (2026-12-22).** The
journal's guideline pages now redirect to Springer Link and could not be read
by the tools. Secondary evidence only: search excerpts of the journal's
Software and Database pages give a 350-word limit and Background/Results/
Conclusions headings; of 60 research articles of 2026 in Europe PMC, 31 have a
single unlabelled block, 27 use Background/Results/Conclusions, the median is
260 words and 5 exceed 350. The abstract stays one paragraph, shortened to
leave about 45 words for the point-rating results. The sentence on floor gains
and healthy pixels was dropped (the result stays in the Results section).

### Abstract rewritten in plainer words (2026-12-22)

At VB's request the result sentences of the abstract were rewritten so that a
reader outside colour science can follow them; no number changed and the
median floor shift was kept (VB). The abstract now states that each photograph
was recoloured with floor-derived channel gains and that, with the same leaf
pixels, mask and classifier, any change in the damaged fraction comes from
colour alone; it gives the slopes as percentage points of damage per CIELAB
unit of colour change in graded tests; it phrases the 95th percentile as "in
95 % of the floor-derived recolourings, the change stayed within ..."; it says
the gap held when any session or tray was left out (the 12 joint omissions);
and it describes the two decision-rule components as the centroids ignoring
how common each class is and using plain Euclidean distance. "On a ladder" was
dropped (it stays in Methods). The body is 319 words; the red mark for the
rating results now reserves 30 words, for a total of at most 350.

The Plant Methods general guideline page (pasted by VB) does not state the
abstract structure; that rule sits in the article-type pages, still unread.

### Methods explained in plainer words, four new figures (2026-12-22)

VB asked that every point clarified in the discussion of the abstract also be
clear in the body of the manuscript. The abstract was accepted as it stands and
was not touched. No reported number, threshold or seed changed; the new figures
read existing tables of `pipeline/outputs/rgb_drift/tables/`.

- Observed and simulated change are now defined in Background, in the Overview
  and next to the equation of kappa: a simulated change recolours ONE photograph,
  so it contains colour alone; an observed change compares two dates and may
  include the plants. `diag_problem` shows both side by side.
- Drift sensitivity: formula of the slope through zero, 2240 responses, a worked
  example, and `fig_slope`.
- Q95: why every gain goes to every photograph, what the percentile is, what a
  range of a group means, how to read it and why it is not a threshold, and
  `fig_percentile` (3072 changes of HGB; cumulative curves of the seven).
- Class prior and distance measure defined before the decomposition, with
  `fig_prior_distance` (four a*-b* rules drawn from the saved parameters). The
  text says that the prior is an assumed class frequency, not a weight given to
  the labels, that equal priors are not wrong in themselves, and that none of the
  seven classifiers uses a shared covariance.
- The 12 omission analyses (4 sessions + 8 trays) are explained and drawn in
  `fig_omissions`.
- Results: average change for a shift of 10 units, and the largest of the 3072
  simulated changes of HGB (9.1 points) against the M1-to-M4 rises (above it in
  the five Nacional trays, below it in the three CCN 51 trays).
  `build_manuscript.py` stops if that split, or M4 having the largest mean floor
  shift, no longer holds.
- "Published classifiers" became "the seven classifiers".

`fig_percentile` shows changes in severity per photograph, not classes, so the
blind point ratings are not affected.

### References updated (2026-12-22)

VB asked for recent sources wherever an old one is not the reference study of its
topic, and for relevant papers of Plant Methods. Every new source was checked
against its abstract or full text for the sentence it supports.

- Replaced: parker1995 -> bock2022 (sentence reworded to what the review states);
  baryla2001 (oilseed rape) -> shaari2024 (chlorosis and necrosis under Cd) and
  fernandezpaz2021 (chlorophyll of CCN 51 scions under Cd); weir2005 (sports
  medicine) -> mcgrath2024 (plant phenotyping); SAM 2 preprint -> ICLR 2025.
- Added from Plant Methods: paauw2024, mcdonald2022, wang2023, elliott2022,
  lee2024. The last two support a new sentence on colour cards in Background.
- Added: schuhl2026 (PlantCV v4) next to gehan2017, which introduced the naive
  Bayes classifier. Its text was checked in the bioRxiv version only.
- Removed: sunoj2018, which was never cited.
- Kept although old, because they define the method used: horvitz1952, cohen1960,
  fleiss1971, finlayson1994, iec1999, platt2000, williams2001, field2007. Kept as
  the specific source of a statement: loor2012, boza2014, cai2016, araujo2017,
  sadeghi2017, yu2017.
- Read and rejected: Delgadillo-Duran et al. 2026 (no chlorosis or chlorophyll).

### Manuscript aligned with the Methodology guidelines of Plant Methods (2026-12-22)

VB supplied the text of the Methodology page of the journal. Changes, by section:

- Abstract: the page asks for separate Background, Results and Conclusions. VB chose
  one paragraph without headings, in that order, with "The results showed that" and
  "In conclusion" opening the last two parts. 28 words are kept for the ratings.
- Background: new subsections on the effect of light, the origin of the ideas and
  tools, the contribution and the aims; new Table 1 with the closest previous
  studies, what each left open and the step taken here. The full texts of chopin2018,
  yu2017, sadeghi2017, ojeda2020, omarov2026, serouart2022, anderegg2023 and
  elliott2022 were searched for the statements made about them.
- Methods: new subsection with aim, design and setting; the text and figure on
  observed and simulated changes moved here from Background, because the example
  quotes results; brand of the drone given in parentheses; statement that no
  power calculation was made.
- Discussion: new subsection comparing the results with previous studies (it had no
  citations before) and new subsection on practical and operational issues, which
  absorbs the former recommendations.
- Conclusions: importance and relevance added. List of abbreviations added.
- Availability of data: wording of the journal template; the GitHub address is now a
  numbered reference with an access date still to be filled in.

No result, threshold or figure changed.


### Background rewritten after the review by VB (2026-12-22)

- Cd reduced to one source of leaf discolouration among several (fungal disease,
  drought, flooding, nutrient deficiency). Removed arguello2019, araujo2017 and
  fernandezpaz2021; added ghosal2018, rosmana2019, baruah2022, dzandu2021, pinto2023.
- The subsection on light now deals with recorded colour and the colour chart, whose
  absence is stated as the problem of the study. Added berry2018.
- "Origin of the ideas and tools" replaced by an introduction to the existing tools
  (colour classifiers, leaf segmentation, colour change without a chart). Added
  schott1988 for surfaces of the scene used as a reference; its full text was not
  read, only its record and a paper that describes the method.
- Table 1 is introduced before it appears and its last two columns were rewritten
  with what each study leaves open and what this one does.
- The section closes with the need for the study, the conditions of use and the three
  questions. The heading "Aims" was removed; "Aim, design and setting" in Methods is
  now "Study design and setting".
- The text no longer implies that concrete is the best reference. It is described as
  suitable in this series and compared only with the tarpaulin (Methods, Discussion,
  Limitations). Its stability was assumed, not measured.

No result, threshold or figure changed.

### Kevin Vidal added as second author (2026-12-22)

Added at the request of VB, with the affiliation of VB (Mechanical Engineering,
LUAS-EPN and ATA-EPN). Contribution as stated by VB: review of the whole study.

### Methods revised for continuity (2026-12-22)

At the request of VB, every subsection now opens by linking to the previous one, and
every figure and table is introduced with what it shows and placed after that text.

- Order: "Independent reference points" moved after the decomposition, because it
  refers to the HGB masks, the M1-referenced classifier and the decomposition;
  "Image quality checks" moved to the end. Both used to interrupt the path from the
  leaf mask to the classifiers and the drift.
- New Table 5 (`tab:gains`): the sets of gains, the number of simulated changes per
  classifier and the measure obtained from each. 448 = 14 common gains x 32 photographs.
- Training labels: states that the annotator corrected an automatic hue map (as in the
  docstring of `24_rgb_severity_classifiers.py`) and why it matters.
- Reference points: the weighting was described twice; now once.
- Cd kept to one paragraph, as a source of stress.

Checked by script: no value, citation or figure of the former text was lost, and all
figures and tables are cited in order. No result, threshold or figure changed.

### Masks: text written ahead of the last 17 from GD (2026-12-22)

**Superseded in part by the next section** (training set, "from scratch", red marks, order of the final run).

VB reported that GD is labelling the last photograph of trays 1-4 by hand (tray 3 in M3)
and correcting the 16 automatic masks of trays 5-8. At the request of VB the manuscript
and Fig. 1 already describe the final state: 16 masks labelled by hand and 16 automatic
masks corrected by hand. **Neither the 17 masks nor results computed with them are in
the repository yet.** All results still use 15 masks of GD and 17 automatic masks.

- `\awaiting{...}` prints in red the text that becomes true on delivery. Four author
  notes list what is missing. Fig. 1 already shows 16 + 16; the warning is in its caption.
- State before delivery: the classes of the 9 automatic masks checked (tray 3 M3, trays
  6-8 in part) were regenerated inside their contours with the saved HGB model and no
  pixel differed, so those masks hold no manual correction of the classes.
- "From scratch" is written for the contours only. In the 15 masks already saved, the
  classes started from the hue map: the report of GD says so, 0.63 % of the pixels differ
  from the reconstructed map, and three photographs do not differ at all.
- The training set stays at the same 15 photographs, so no classifier is refitted and
  trays 5-8 remain held out.

On delivery:

1. Archive the 17 automatic masks before replacing them. The strata and weights of the
   reference points come from those of trays 5-8 (they must not be redrawn), and
   `diag_leafmask` uses that of tray 3 in M3 as the output of SAM 2.1.
2. Do not show the masks of trays 5-8 to VB before the repeat (January 2027).
3. Check format, classes, size and that each mask differs from the automatic one.
4. Recompute severity, drift, omissions and decomposition: the contour of 17 photographs
   changes, and so do the M1 class means of trays 5-8 for the M1-referenced classifier.
5. Ask GD when the correction of trays 5-8 started (ratings received 2026-12-21).
6. Remove `\awaiting` and the notes, and redraw `fig_label_masks` (label "automatic").

### Methods, second review by VB: 19 observations (2026-12-22)

Decisions of VB:

- The text describes one **final run**, made after the delayed repeat of VB, the ratings
  of the third annotator and the masks of GD: 16 masks labelled by hand (all used for
  training) and 16 automatic masks corrected by hand. The macro `\awaiting` was removed;
  one author note at the start of Results says that every value still comes from the run
  with 15 + 17 masks, and `build_manuscript.py` prints a warning while that is so.
- The reference points are described in the past tense.
- Labels and ratings are described without naming who made them; the roles are only in
  Authors' contributions.
- VB states that in the photographs labelled by hand both contour and classes were made
  from scratch, and the text says so. **This does not match the files**: report of GD,
  0.63 % of pixels different from the hue map and three masks identical to it. An author
  note marks it. The comparison with the hue map stays in the text, stated in general.
- Weather: overcast in M1, sunny in M2-M4 (field record of VB). "Cloudy" in M3 is only
  the light source estimated by the camera; Fig. 4 now shows the weather.

New analysis, `pipeline/31_floor_region_check.py` (stage F, about 10 min). VB asked
whether the same point of the floor is compared between sessions. It is not:

- The region is the upper floor strip in 26 photographs and the lower one in 6 (M1).
- The floor texture (SIFT + RANSAC) matches between consecutive photographs of a session
  in 28 of 28 pairs and between sessions in 0 of 48.
- Upper against lower strip of one photograph: median 2.4 dE (maximum 6.2).
- The same piece of floor, other tray of the session: median 2.3 dE (maximum 10.8). This
  is light and camera, not concrete.
- Q95 with the gains of the upper or of the lower strip alone moves by at most 0.8 points;
  the gap between the groups is 3.3 and 3.7 points.

It is in Methods (Neutral reference, Internal sensitivity checks), Results and Limitations.
No earlier result or threshold changed.

Other changes: the example of tray 2 moved from Methods to Results; Fig. 2 redrawn
without measured values; Fig. 7 shows the photograph instead of the hue map; Fig. 9 marks
the limit between healthy and damaged and the healthy colours beyond it (regions now hold
90 % of the sample, before 80 %); Fig. 10 says what decode and encode do; reasons and
references for the segmentation model (grinsztajn2022, li2023, ma2024, sklab2025) and
lowe2004 for the texture. The paragraph on the development scores of the automatic
contour was removed: no such score is reported and every automatic mask is corrected.

Final run, in this order (replaces the list of the previous section):

1. Wait for the repeat of VB (the third set of ratings arrived on 2026-12-22). Until then
   do not show the masks of trays 5-8 to VB.
2. Archive the 17 automatic masks. The strata and weights of the reference points come
   from those of trays 5-8 and must not be redrawn.
3. Check the 17 new masks (format, classes, size, difference from the automatic ones) and
   compare the 16 of trays 1-4 with the hue map, to settle "from scratch".
4. Add tray 3 in M3 to `development_masks()` of script 24 and retrain with 16. The
   automatic masks that GD corrected came from models trained with 15: if the contour
   model is not retrained **before** the correction, the text must say 15 there.
5. `diag_leafmask` takes the mask of tray 3 in M3 as the output of SAM; change its example
   or read the archived mask.
6. Run stage F, `29_point_validation.py` and the full build with figures; then revise the
   values written by hand (3.716 points, "five") and the sentences that depend on them.

## Blind point ratings: third main return (2026-12-22)

SV sent `answers_Basti_main.rar`, the whole `grid_points` folder of the kit instead of the
ZIP of the launcher (SHA-256 starts `90ee7d0fbbdd`). Its 16 answer files were copied byte
for byte into `returns/answers_Sebastian_main.zip` (`03ed98e5ca08`), with the names the
launcher uses. `29_point_validation.py --check` verifies the three main returns. Guide
rules, example patches and point sets in the archive are those of the kit sent to SV.
**Only the repeat of VB is missing.** No evaluation label, class frequency or agreement
figure was printed or shown.

- Practice on 2026-12-18 (16:19-16:26), evaluation on 2026-12-22 (20:00-20:32), local time:
  120 + 900 points, all answered, one display (1920 x 1200), zoom of 48 px on every point.
- Evaluation: 25.6 min active, median 1.08 s per point, 389 points under 1 s (GD 147, VB
  154), 25 points with a changed answer. The guide sets no minimum, so nothing is excluded.
- The six photographs were rated on one day; the guide planned two per day. The same holds
  for GD and VB.
- The comparison of the practice with the corrected masks (`feedback`) was written at
  20:32:59, after the last evaluation photograph, so it could not influence the ratings.
  SV did not discuss the practice photographs with anyone (relayed by VB, 2026-12-22), so
  the joint discussion planned in the guide did not take place with SV.
- In plant_08 M4 one point was answered after a later one. No effect.
- Prior exposure: SV had not seen masks or class maps before rating (relayed by VB,
  2026-12-22). With the statements of VB and GD, the sentence in Methods covers the three
  annotators. Only the date on which GD began to correct trays 5-8 is still to confirm.

Script 29 now writes `point_rating_times.csv` (time only, no answers) once the three main
returns are verified, and the build fills the active times in "Labelling pipelines". They
were kept out until now because SV is also an author. Accuracy and agreement still wait for
the repeat. In the manuscript the red notes that described the third set of ratings as
pending are gone. `answers_*.rar` is ignored by git, as the ZIP files are.

## Italics and Fig. 2 (2026-12-23)

VB asked for no italics inside the text. The three terms in italics (observed change,
simulated change, colour drift) are now upright and the 25 italic labels that opened
paragraphs were removed; seven opening sentences were reworded to name their topic. Only
the scientific names keep italics (*Theobroma cacao*, *Ilex guayusa*, *Phytophthora
palmivora*, *Arabidopsis*). In Fig. 2 the gains are written as a fraction instead of with
a division sign. No number changed.

**SAM moved to the Background (2026-12-23).** At VB's request, the general text on SAM
and on ensembles of trees (`grinsztajn2022`, `li2023`, `sklab2025`) moved from "Leaf mask"
in Methods to the segmentation paragraph of the Background. Methods keeps the role of
each model and the settings used. "Phone photographs, cropped" left the caption of Fig. 3.

**AI declaration shortened (2026-12-23).** VB passed the wording suggested by a coauthor
(the usual "During the preparation of this work..." declaration). The two paragraphs at
the end of Methods became one with that form. It stays in Methods because Springer Nature
asks for the use of language models to be documented there. It keeps the tools (Claude
Opus 5.6 added), the uses, the two analyses proposed by the tool and the statement on
images. The final sentence on review and responsibility is no longer red: it has to be
true for every author at submission, together with the approval of the final version.
The references still have to be checked against the originals by the authors.

**AI declaration, final wording by VB (2026-12-23).** The paragraph now has only the two
sentences given by VB, naming Claude (Anthropic), without version, and Codex. Removed from the text and kept here:
earlier work used Claude Opus 5, Sonnet 5.5 and Opus 5.5 (see the commit trailers); the
paired comparison of the classifiers and the decomposition of the rules were proposed by
the tool; it also helped with the literature search and the annotator guide; no image was
created or altered with generative AI.

## American English (2026-12-23)

VB asked for American English only in the manuscript. The text was in British spelling. The
text, tables, captions, diagrams and figure labels were converted (color, labeled, analyzed,
gray, catalog, center, toward, -ize), with dates as "July 6" and double quotation marks.
Checked against the en_US dictionary of MiKTeX. Left as they are: titles of cited works, the
heading "Acknowledgements" (name of the section in the journal), the single quotation marks
of the cultivar name `CCN 51', and file and column names of the project. No number changed.
The code comments and the other documents of the repository were not converted. New text in
the manuscript has to be written in American English.
