# Plant Methods revision · 11 December 2026

[Revised manuscript](manuscript/manuscript.pdf) · [Additional file 1](manuscript/additional/Additional_file_1.csv) · [Original review](../peer_review/review.md)

The revisions use the existing 32 photographs. No new campaign or laboratory Cd result is assumed. The original review describes the earlier draft at commit `20c0237`. Its page and line references refer to that version.

## Changes and evidence

| Finding | Revision | Remaining limitation |
|---|---|---|
| Information passed across contour validation folds | Removed the old pooled IoUs from the text and Fig. 8. The SAM trainer now generates inner training prompts and chooses both hysteresis thresholds without the outer tray. It saves per-fold thresholds separately from the final production thresholds. | The archived models and masks remain unchanged. No new SAM performance estimate is claimed. The standalone coarse-model script labels its own pooled scores as development calibration. |
| Fine detail differed by session | Script 27 measures masked area, channel extremes and Laplacian variance. Session medians were 26, 214, 17 and 203. Increasing Gaussian sigma from 1.5 to 2.5 pixels changed full-mask HGB severity by a median absolute 0.20 percentage points and a maximum 0.39. | This check holds the masks fixed. It cannot diagnose defocus or establish how segmentation would respond. It does not replace the main sampled drift analysis. |
| Evidence for transfer of floor colour changes | Reported signed channel correlations beside the magnitude correlations. Early lightness changes correlated strongly (0.931), whereas the red–green correlation was negative (−0.317). | The reference-transfer checks below quantify agreement between changing colour distributions. |
| Training and label provenance | Methods, Table 3 and Figs. 2, 7 and 10 separate corrected and automatic masks, the reconstructed hue map, the single draw shared by three methods, SVM subsampling, the separate HGB draw and M1 fallback. The 0.63% discrepancy describes maps. | Direct editing histories were unavailable. Accuracy and time still require independent annotations. |
| Figure legibility | Regenerated six diagrams and five plots or composites. The decision-region rasters now measure about 412 ppi at 170 mm. Enlarged annotations, clarified example selection, added the canopy class key and outlined the floor in dark and white strokes. | Check the journal proof at its assigned print width. |
| Cd units | Corrected five legacy scripts and 19 CSV headers to `dose_mg_L`. Compared all 19 tables against the earlier versions after header substitution. The values were unchanged. | These are nominal treatment concentrations. No tissue Cd or causal response is inferred. |
| Reproducible build | Added dependency pins, an input inventory and a verifier. The document build no longer reads an untracked contour summary. It checks subprocess results and reruns LaTeX until references stabilise. | The inventory records the local snapshot. Archiving data, licences and the repository DOI remain outstanding. |

## Verification

- All 32 photo-level texture measurements and both smoothing results matched the earlier independent calculations within numerical precision. The supplementary file joins by tray, session, filename and leaf-pixel count.
- The fold regression tests perturb held-out data and check which trays influence each prompt and threshold. A separate reduced-resolution integration run used the 15 development photographs, three boosting iterations and all four tray splits through the SAM crop sampler. This was a software test only.
- A clean document build with the supplied tables and figure assets, without the classifier folder, matched the generated TeX, the supplement and extracted text on all 40 PDF pages.
- The schema now uses `px_reconstructed_vs_saved`, `severity_reconstructed` and `severity_saved` in the label comparison table, and `nominal_cd_mg_per_L` in Additional file 1. Update external readers of the previous column names.

## Scope of the 16 December 2026 manuscript

The manuscript uses the existing 32 photographs. Its primary endpoint is
the 95th percentile of absolute simulated severity change (Q95), conditional
on the archived images, floor-derived gains and fixed classifiers and masks.
The concrete floor provides candidate gains. It has no calibrated target values.
Independent repeatability measurements would be needed to validate coverage
of a severity detection threshold. The archived tables retain their original
MDC95 column names for compatibility.

The main comparison retains the archived 20,000-pixel sample from each
image. The manuscript reports the HGB full-mask sensitivity check from
the [review archive](../peer_review/review.md), reproduced by
[`hgb_census.py`](../peer_review/hgb_census.py), and the early-session
sensitivity analysis, recalculated from the existing long table on each
manuscript build. The restored December 11 draft includes the planned
independent assessment, accuracy table, author notes and rating workflow.
The [annotator guide](planning/annotator_guide.pdf) replaces the original
calendar. The [coordinator instructions](README.md) describe collection
and scoring. Image acquisition is complete.

### Internal checks completed on 16 December

[Additional file 2](manuscript/additional/Additional_file_2.zip) contains
the five script 28 tables. Removing an entire session from images and both
gain endpoints left 24 images and 48 gains. Removing a tray left 28 and 84.
The difference between the smallest centroid Q95 and the largest other Q95
was positive in all 12 omissions. Models and M1 centroids remain fixed even
when the recipient and gain sets exclude M1. This tests sensitivity to the
simulation sample. It cannot estimate out-of-training performance.

The floor-based transformation reduced the healthy-mask median colour
distance in 21 of 24 M1 contrasts, compared with 19 for a common gain,
13 for the other trays' median gains and nine for the tarpaulin.
The four overlapping spatial halves gave 16–20 improvements. All these
counts reuse photos. The selected floor region can move between dates.
Growth, changes in mask membership and local illumination limit inference
about the colour of individual leaves.

### Pending external evaluation

- **Same crop** — [Cocoa Leaf Dataset with Twelve Classes](https://data.mendeley.com/datasets/8ss3zgcssf/1),
  CC BY 4.0. The authors describe 4,753 field photographs with 6,021
  bounding boxes. The metadata warn that some capture bursts span splits.
  Group by capture session, select a subset before running predictions and
  collect blind point labels or manual masks using the frozen cacao rules.
  Boxes alone cannot establish diseased area. Only the catalogue was checked.
- **First candidate** — [Wheat Foliar Diseases in Context](https://zenodo.org/records/15310826),
  CC BY 4.0. On 16 December the central directory of
  `EFDv2_segmentation.zip` had 315 training and 72 validation image/label
  pairs matched by stem. One validation pair, `BF0A5494_4`, decoded as a
  1024 by 1024 RGB image and an equally sized single-channel mask with codes
  0, 2 and 3. Only the directory and this pair were inspected. Confirm the
  label dictionary, leaf denominator and field/plot grouping before scoring.
- **Secondary candidate** — [Plant leaves image segmentation dataset](https://zenodo.org/records/14707857),
  CC BY 4.0. The archive contains 56 beet and 95 rye disease image/mask
  pairs by directory counts. Leaf and disease directories have disjoint
  filenames. The separate inventory has fewer entries than the archive.
  Establish correspondence or independently delineate leaf area before
  estimating a within-leaf fraction.
- **Temporal option** — [aligned wheat leaf sequences](https://www.nature.com/articles/s41597-026-06567-y)
  describe 12,520 images across 1,032 series. Check mask provenance,
  licensing and sequence access before use. Natural disease progression
  precludes treating these as stable targets.

Freeze the eligibility rules, source grouping and class mapping before
examining performance. Use original RGB images with verified leaf contours.
Keep the supplied validation split independent of any adaptation. Compare
the same controlled gain directions with fixed masks and models, and report
per-source sensitivity and baseline accuracy separately where classes match.
The tray-specific M1 model requires linked baseline imagery. Exclude it
with an explicit reason in cross-sectional data. Gains transferred from
cacao represent scenarios only. External performance remains unmeasured.

## Author confirmations before submission

- Confirm competing interests, author roles and approval, institutional
  permissions for plant material, and the funding title and funder role.
- Confirm the nursery acknowledgement and AI-use disclosure with the
  contributors. Check the existing records for application volume and
  timing relative to the photographs if needed for the final description.
- Establish access terms and licences for the photographs, masks, weights
  and code. Confirm the planned archive and DOI before claiming a release.

## Status of the red marks on 21 December 2026

Two of the four rating returns are verified. The [development log](../DEVELOPMENT_LOG.md)
lists the deviations to report.

**Waiting for the ratings.** Abstract (results and conclusions), accuracy table
and its paragraph, labelling pipelines, comparison with the ratings in the
Discussion, Conclusions and the SV contribution. When all four returns are
verified, also enter the practice agreement, the active time per annotator,
the missing group discussion before the evaluation, and the practice feedback VB
received after the first photograph.

**Waiting for the authors.**

- Prior exposure of SV to masks or class maps of the evaluation photographs.
- Scopus and Web of Science queries, which need library access.
- Repository: it was private and had no licence on this date. Choose the
  licences for code and data, make it public and archive a version with a DOI.
- Final approval by every author.
