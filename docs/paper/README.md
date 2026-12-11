# Plant Methods paper

Colour-drift robustness of RGB severity scoring in cacao seedlings.

| what | where |
|---|---|
| **manuscript (read this)** | `manuscript/manuscript.pdf` |
| text to edit | `manuscript/manuscript.template.tex`, `manuscript/references.bib` |
| photo, mask and result figures | `manuscript_figures.py` -> `manuscript/figures/fig_*` |
| phone photos of the site (input of `fig_site`) | `site_photos/` |
| diagrams | `manuscript/figures/tikz/*.tex` -> `manuscript/figures/diag_*.pdf` |
| plan, summary for co-authors, guide for annotators | `planning/*.pdf`, made by `planning/build_pdfs.py` |

```powershell
python docs/paper/build_manuscript.py               # everything (about 2 min)
python docs/paper/build_manuscript.py --no-figures  # text and diagrams only
```

- Do not edit `manuscript/manuscript.tex`: it is written from the template.
  Every `@@NAME@@` is a number read from `pipeline/outputs/rgb_drift/tables/`.
- Red text (`\pending{...}`, `\missing`) marks what is still to be completed.
- The figures need the local folders of `hsv_hgb_v2_classifier/` (photos,
  masks, models), which are not versioned. `--no-figures` does not.
- Class maps are the saved mask files over the photographs. The build stops
  if a figure would show the classes of a held-out photograph before the
  blind labelling is finished.
