# Chlorophyll-Image-Analysis — brief for Claude Code

Vegetation indices and leaf severity in cacao from proximal multispectral
photos (DJI Mavic 3M fixed on a ladder, camera ~1.98 m above the floor,
over trays of seedlings in nursery bags).
8 plants (plant_01-05 Nacional, plant_06-08 CCN51; plant_01 and plant_06 are
the Cd-free controls) × 4 missions (2026-07-06, 07-14, 07-20 multispectral;
2026-08-04 RGB only). Project LUAS-EPN (PIM-24-01, ATA-RG, Escuela
Politécnica Nacional, Ecuador). Author: Ing. Victor Berrazueta; severity
scripts and SAM2 tooling: Gissel Davila.

**Read first**: `README.md` (map and how to run), then
`docs/DEVELOPMENT_LOG.md` (why every decision was taken — 22 rounds plus
the 2026-10 revisions), `docs/METRICS_REPORT.md` (how each metric is
computed), `docs/USAGE_GUIDE.md`, `docs/DATA_MANIFEST.md`.

## Rules of this repository

- **English only**: code, comments, file and folder names, figure text,
  CSV columns, docs. No Spanish identifiers or outputs.
- **`pipeline/paths.py` is the single source of paths.** Never build a path
  by hand or use a relative `"data/..."` (the terminal usually sits in
  `pipeline/`; `data/` is its sibling).
- **Every file in `pipeline/outputs/` must be regenerable by a script.** No
  hand-made tables or figures; if an analysis is worth keeping, it goes into
  a numbered script and into `pipeline/run_all.py`.
- Numbered scripts cannot be imported normally (a module name cannot start
  with a digit): load them with the `_import(path, name)` helper.
- `pipeline/run_all.py` is the reproducible entry point; keep its step list
  in dependency order when adding a script.
- Results that were reported (abstract, paper) must stay bit-for-bit
  reproducible: fixed seeds, no silent changes of thresholds. If a change
  moves a number, say so in the development log.

## Methodological decisions already taken (do not reopen without asking)

1. No calibration to absolute chlorophyll: indices are RELATIVE
   (pseudo-reflectance, no panel in the field). **GNDVI is the main index**;
   CI_RE is support only (the 730 nm RE band saturates in 61-98% of leaf
   pixels).
2. Reflectance mode `no_panel`; black level 3200; saturation threshold
   60000 DN.
3. **Default mask method: ExG on the RGB** (`paths.DEFAULT_METHOD = "exg"`),
   transferred to the MS cube by a per-capture SIFT+RANSAC homography, with
   colour-filtered hole filling, NIR growth with tarp/pot veto, 7 px erosion,
   adaptive shadow filter. SAM2 is kept as the prompt-based model for
   object-level work (canopy area) and is the layer (`prod_sam2`) used by the
   severity scripts 19-21.
4. Severity: 19 = HSV classes on the whole mask; 20 = CIELAB distance to the
   plant's own Mission 1 centroids; 21 = % of pixels below the plant's own
   Mission 1 GNDVI median. 20/21 rarefy to a constant N per variety group
   (seed 20260928 + per-capture CRC32) and report quartering Q1-Q4. Mission 4
   is RGB only: in 19 and 20, skipped by 21.
5. The study-level verdict (no detectable Cd-chlorophyll relation; variety
   separates more than dose; illumination confounds missions) holds for all
   three mask methods — see `docs/METRICS_REPORT.md` §3-4.

## Environment

Windows 11, Python 3.14 (`py`), `requirements.txt`; torch 2.11.0+cu128 for
the RTX 5060 (Blackwell needs cu128); exiftool via `EXIFTOOL` env var / PATH
/ `~/exiftool/exiftool.exe`. SAM2 checkpoints in `models/` (not versioned).
