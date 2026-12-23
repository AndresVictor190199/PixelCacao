# Plant Methods paper

Colour-drift robustness of RGB severity scoring in cacao seedlings.

| what | where |
|---|---|
| **manuscript (read this)** | `manuscript/manuscript.pdf` |
| text to edit | `manuscript/manuscript.template.tex`, `manuscript/references.bib` |
| photo, mask and result figures | `manuscript_figures.py` -> `manuscript/figures/fig_*` |
| phone photos of the site (input of `fig_site`) | `site_photos/` |
| diagrams | `manuscript/figures/tikz/*.tex` -> `manuscript/figures/diag_*.pdf` |
| current rating schedule, software and reference atlas | [annotator guide](planning/annotator_guide.pdf), made by `planning/build_rater_kits.py` |
| historical planning files | `planning/plan_rev2.pdf` and `planning/work_summary_rev2.pdf` predate the current protocol and schedule |

```powershell
python docs/paper/build_manuscript.py               # everything (about 2 min)
python docs/paper/build_manuscript.py --no-figures  # text and diagrams only
```

- Do not edit `manuscript/manuscript.tex`: it is written from the template.
  Computed values come from `pipeline/outputs/rgb_drift/tables/` and `manuscript/figures/assets/figure_values.json`.
- Red text marks the author confirmations and blind results still to be completed.
  See [revision notes](revision_notes.md) for the pending external evaluation.
- The figures need the local folders of `hsv_hgb_v2_classifier/` (photos,
  masks, models), which are not versioned. `--no-figures` does not.
- Training panels use saved or reconstructed labels. Simulated maps use the specified classifier and gains. The build stops
  if a figure would show the classes of a held-out photograph before the
  blind labelling is finished.

## Coordinator instructions for blind ratings

The coordinator needs the archived HGB model and scikit-learn 1.8.0 for
scoring. The project workstation has a local environment for this purpose.
Use `.\.venv-rgb\Scripts\python.exe` in place of `py -3.14` in the analysis
commands below. On another computer install the pinned dependencies from
the root requirements file. Raters use only their own kit's requirements.

From the repository root, run `py -3.14 docs/paper/verify_inputs.py` and
`py -3.14 docs/paper/planning/build_rater_kits.py` to rebuild the three
personal ZIP files. The generated kits include only the eight original
photographs, blind points, the two practice masks, the rule and atlas,
the guide, the labeller and the personal launcher. Distribute each named
ZIP privately. The software runs locally. Keep the sampling design, manuscript,
reports, automatic masks and returns away from the raters until closure.

1. Review visible class definitions, then practise independently. Discuss
   only the two practice photos. Record agreement on the rule and the same
   version of the criteria for all three people before starting the six
   evaluation photos. Record prior exposure to these photos or outputs.
2. Save the unopened `answers_Victor_main.zip`, `answers_Gissel_main.zip`
   and `answers_Sebastian_main.zip` in
   `hsv_hgb_v2_classifier/grid_points/returns/`. A coordinator outside the
   rating task can collect files, or Victor can store them unopened.
   `py -3.14 pipeline/29_point_validation.py --check` reports completion
   and integrity without showing answers. With the three main returns it also writes the active
   times to `point_rating_times.csv`, which holds no answers. Resolve incomplete exports privately.
3. Victor repeats the same six photos in a fresh order at least seven full
   days after finishing his main pass. Add `answers_Victor_repeat.zip` to
   the same folder. The repeated labels contribute only to within-rater
   agreement. Keep all original ZIPs as private source data.
4. After closure, rerun the input verifier and execute
   `.\.venv-rgb\Scripts\python.exe pipeline/29_point_validation.py`. It reconstructs the seven
   classifiers with script 24 and writes `point_agreement.csv` and
   `point_accuracy.csv` in the RGB tables folder. The exploratory decision
   rules of script 30 are scored on the same points in
   `point_accuracy_decision_rules.csv`, kept apart from the planned table. Review the six photo rows
   alongside the pooled estimates before entering results in the template.
   Calibration scores and time are excluded. A missing value denotes an
   undefined denominator. The timing columns are active minutes.

Responses are joined on photograph, point ID and coordinates. The primary
rating requires two matching definitive responses. An uncertain majority
and three different responses are counted separately. Agreement uses all
five categories with stratum area weights. For accuracy the automatic
contour supplies the background class. Class IoU and F1 include contour
errors. Each side's severity divides its weighted damage by its own weighted
leaf area on the same resolved points. Estimates use the stratum area per
sampled point. The pooled ratio is calculated over weighted points across
the six photos. The six photos represent four trays, with repeated dates
and a deliberate emphasis on M4. Results describe these images.

Finish all blind ratings before any complete mask editing. If dense masks
are needed, freeze the originals, use a separate annotation directory,
start the independent manual subset from raw photographs and document
assisted editing separately. Keep new masks out of the training inputs and
repeat all comparisons on frozen predictions before considering refitting.

## Reproducing the December revision

See [revision notes](revision_notes.md) for the analysis boundary, tests and remaining decisions.

A document-only build uses Python, NumPy, pandas, pdfLaTeX with TikZ and standalone, and BibTeX. The supplied figures and result tables suffice for `--no-figures`. No local classifier models or contour scores are read in that mode.

For a local replay of the RGB analyses, restore the study files in the existing classifier directory and install the versions in the root requirements file. From the repository root run

```powershell
python docs/paper/verify_inputs.py
python pipeline/run_all.py --stage F
python docs/paper/build_manuscript.py
```

Script 28 reads the stored simulation tables and 32 originals. Run it alone
with `py -3.14 pipeline/28_rgb_robustness.py` to regenerate the five sensitivity
tables included in Additional file 2. Script 30 (about 47 min, serial) writes the
three `decision_rule_*.csv` tables of the decomposition of the decision rules;
the build puts them in Additional file 3, draws `fig_decision_rules.pdf` from them
and stops if a claim of that section no longer holds. Script 29 defers scoring until all four
returns pass verification. The input manifest covers 114 study files including
the archived models, photos, masks, mask origins and point materials.

The review used Windows, Python 3.14, scikit-learn 1.8.0, joblib 1.5.3, OpenCV 5.0.0.93, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.3, rasterio 1.5.2, Matplotlib 3.10.9 and MiKTeX. For the classifier comparisons we set OMP_NUM_THREADS=6 and OPENBLAS_NUM_THREADS=4. The fold regression tests use PyTorch and run on CPU with `python hsv_hgb_v2_classifier/test_contour_folds.py`.

## Shared copy in Overleaf

`py docs/paper/overleaf_zip.py` packs the built manuscript in `PixelCacao_overleaf.zip`
(not versioned). In Overleaf use New project > Upload project. That copy is the filled
`manuscript.tex`: edits made there are lost in the next build unless they are carried back to
`manuscript.template.tex`. Download the Overleaf source and merge it before building again.
