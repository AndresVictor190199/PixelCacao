# Reproducibility of the reference run (2026-10-15)

`pipeline/outputs/` holds the results of **one clean run** of
`python pipeline/run_all.py`: every previous output deleted, the 24
reflectance cubes rebuilt from the raw TIFFs, Python 3.14.5, torch
2.11.0+cu128, RTX 5060 Laptop GPU. 37 steps (the pipeline now has 35: the
synthetic-data figure of script 10 is made once instead of three times),
all successful, 100 min in total. Durations: `pipeline/outputs/run_log.txt`.

## Compared with the earlier runs

The new outputs were compared file by file against (a) the previous
English-named run of the `Gissel_Davila` branch (commit `294e47c`
working tree, 2026-10-09) and (b) the Spanish-named outputs committed in
that same commit (names translated).

| comparison | result |
|---|---|
| reflectance cubes (24 × 154 MB) vs the cubes of the earlier run | **byte-identical** |
| pixel arrays (`*_px.npy`, 216), maps, index tables, statistics, correlation matrices, descriptives — all three mask methods — vs the Spanish outputs | **numerically identical** (the only differences are translated column names and labels) |
| vs the English outputs of 2026-10-09 | 103 arrays and 17 tables identical; 12 files differ, **all traced to one SAM2 pixel** (below) |
| confusion matrix | identical to the 2026-09-10 values: ExG TP 12,776,307 / FP **635** / FN 2,147,982 |

## The one source of non-determinism: SAM2 on GPU

SAM2 inference is not bit-reproducible between runs. In this re-run it
changed **1 pixel** of the `prod_sam2` mask of `plant_02` 2026-07-20 and 10
pixels of the raw `sam2` mask of `plant_08` 2026-07-20 (of ~10⁶ per mask).
Everything downstream of that mask moves accordingly, and only for that
capture: its severity changes by ≤ 0.01 percentage points, its mask pixel
counts by 1-74 pixels, its GNDVI median by 1·10⁻⁵. No other capture
changed at all. The headline numbers of the study (variance decomposition,
ICC, dose-response r, variety gap, plant ranking) are identical.

Consequence: results that depend on SAM2 masks (severity scripts 19-21, the
`sam2` method) are reproducible to ~0.01 pts, not to the bit; ExG and
spectral results are bit-for-bit reproducible. The rarefaction seeds of
scripts 20/21 are deterministic (`RAREFACTION_SEED` + per-capture CRC32).

## Checking your own copy

- `docs/data_manifest.csv` lists size and SHA-256 of every input
  (`data/`, the versioned `raw_data/`, the SAM2 checkpoints and the cubes
  produced by this run). A rebuilt cube must match its hash.
- After `run_all.py`, compare your `pipeline/outputs/` with the committed
  one: ExG and spectral CSVs/arrays must be identical; SAM2-derived ones
  may differ as described above.
