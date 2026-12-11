# Data manifest

What the framework reads, what comes with the repository, what has to be
obtained separately, and how to check that a copy is byte-identical to the
one the published results were computed with.

The per-file list with size and SHA-256 is
[`data_manifest.csv`](data_manifest.csv), regenerated with:

```powershell
python tools/make_manifest.py
```

> **State of this repository since 2026-10-26**: `data/`, `raw_data/` and
> `deliverables/` are no longer in the working tree. They are still in the
> git history and come back with
> `git restore --source 60c35f7 -- data raw_data deliverables`.
> The tables below describe them as they are once restored. The RGB paper
> (scripts 24-26) does not use them: it reads the 32 JPGs of
> `hsv_hgb_v2_classifier/plant_dataset/`, which are local only.

## In the repository (data/, raw_data/: in its history)

| folder | content | files | size |
|---|---|---|---|
| `data/plant_XX/visit_2026-07-06\|14\|20/` | the 24 multispectral captures used by every index script: 4 single-band 16-bit TIFFs (`_MS_G`, `_MS_R`, `_MS_RE`, `_MS_NIR`) + the RGB `_D.JPG` | 120 | 1.0 GB |
| `data/plant_XX/visit_2026-08-04/` | the 8 RGB photos of Mission 4 (no MS bands were saved that day). Copied there by `22_mission4_ingest.py` from `raw_data/`; versioned so that 19/20 can run without it | 8 | 40 MB |
| `raw_data/Mission4_040822026/DJI_202608041126_001/` | the SD-card folder of Mission 4 that scripts 16 and 22 read (8 JPG + PPK/timestamp files) | 12 | 63 MB |
| `pipeline/outputs/` (except `cubes/`) | every table, figure, map, pixel array and mask of the reference run | 866 | 1.1 GB |

Plant ↔ capture assignment: the field convention is **number of stones on
the stick in the lower-left corner = plant number**. For Missions 1-3 the
photos were sorted into `data/` by hand; for Mission 4 the mapping is
`MISSION_4` in `16_rgb_color_missions.py` (`_0002` → plant_01 … `_0009` →
plant_08).

| plant | variety | Cd dose (mg/L) |
|---|---|---|
| plant_01 | Nacional | 0 (control) |
| plant_02 | Nacional | 0.5 |
| plant_03 | Nacional | 1.0 |
| plant_04 | Nacional | 1.5 |
| plant_05 | Nacional | 3.0 |
| plant_06 | CCN51 | 0 (control) |
| plant_07 | CCN51 | 1.5 |
| plant_08 | CCN51 | 3.0 |

## Not in the repository

GitHub rejects any single file over 100 MB, so these are excluded in
`.gitignore`:

| what | where it goes | size | how to get it |
|---|---|---|---|
| SAM2 checkpoints | `models/sam2.1_hiera_base_plus.pt`, `models/sam2.1_hiera_small.pt` | 309 + 176 MB | public download from Meta (below) |
| reflectance cubes | `pipeline/outputs/cubes/plant_XX_<visit>_cube.npy` | 24 × 154 MB | **regenerated** by the first step of `run_all.py` (`run_pipeline.py`); the manifest lists their SHA-256 so a rebuilt cube can be checked |
| full SD-card copies of the 4 missions | `raw_data/Mission1_07062026_end/`, `Mission2_07142026/`, `Mission3_07202026/`, the other `Mission4_040822026/` sub-folders | ~11 GB | **not needed** to reproduce the results (the 24 captures are already in `data/`); available from the project team (Victor Berrazueta, LUAS-EPN) on request |

SAM2.1 checkpoints (from [facebookresearch/sam2](https://github.com/facebookresearch/sam2),
*Download Checkpoints*):

```
https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
```

Place them directly in `models/`. Their SHA-256 is in `data_manifest.csv`
(set `models`); a downloaded file with a different hash will not give the
same SAM2 masks.

## Reproducibility of the reference run

The clean re-run of 2026-10-15 (every output deleted, cubes rebuilt from
the TIFFs) and its comparison against the earlier outputs are documented in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).
