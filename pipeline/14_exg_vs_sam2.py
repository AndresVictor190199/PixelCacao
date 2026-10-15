"""
14_exg_vs_sam2.py
=================
Isolated comparison of the two segmentation candidates on RGB (ExG and
SAM2), without the spectral mask in between. Explicit request from Victor:
in the old combined comparison figure (script 13) the fill of the ExG mask
was drawn in solid blue, which is confused with the blue of the background
tarp -- exactly the color the mask is supposed to EXCLUDE.

Here each mask is drawn as a CONTOUR (thick line) + faint fill, not a solid
fill: the contour stays visible on any background color (blue tarp, green
leaf, dark pot), and the weak fill lets the real texture show underneath so
one can judge by eye whether there is tarp inside.

No vegetation index is computed here either.

Since the 13th round it draws the PRODUCTION masks (the ones that go into
the index calculation), not the raw ones: ExG already includes leaf-hole
filling and NIR growth, and with the raw ones the figure showed a version
of the method that is no longer used.
"""

import importlib.util
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import paths

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]

# magenta and golden yellow: neither is confused with the blue of the tarp
# nor with the green/greenish-yellow of the leaf.
C_EXG = "#ff2fa6"
C_SAM = "#ffd400"
C_SAM_ONLY = "#ff4500"   # what SAM2 adds and ExG does not -- the hole filling
C_EXG_ONLY = "#00d4ff"   # what ExG adds and SAM2 does not


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fm = _import(BASE / "13_mask_figures.py", "fm")   # reuses load() and paint()


def paint_contour(ax, rgb, mask, color, alpha_fill=0.22, thickness=2.6, title="", sub=2):
    s = (slice(None, None, sub), slice(None, None, sub))
    img, m = rgb[s], mask[s]
    ax.imshow(img)
    if alpha_fill > 0:
        c = matplotlib.colors.to_rgb(color)
        ov = np.zeros((*m.shape, 4))
        ov[m] = [*c, alpha_fill]
        ax.imshow(ov)
    # RETR_CCOMP also brings the contours of internal holes (e.g. the pot
    # hole inside the foliage), not only the outer edge.
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        c = c.reshape(-1, 2)
        if len(c) > 2:
            xs, ys = np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1])
            ax.plot(xs, ys, color=color, linewidth=thickness)
    ax.set_title(title, fontsize=9, loc="left", pad=4)
    ax.set_xticks([]); ax.set_yticks([])


def figure(cases):
    fig, ax = plt.subplots(len(cases), 4, figsize=(17, 4.35 * len(cases)))
    for r, (p, v) in enumerate(cases):
        m, rgb = fm.load(p, v)
        exg, sam = m["prod_exg"], m["prod_sam2"]   # PRODUCTION, not raw

        fm.paint(ax[r, 0], rgb, title=f"{p} · {v}\nreal color (no mask)")
        paint_contour(ax[r, 1], rgb, exg, C_EXG,
                      title=f"ExG on RGB — {100*exg.mean():.1f}% of the frame")
        paint_contour(ax[r, 2], rgb, sam, C_SAM,
                      title=f"SAM2 on RGB — {100*sam.mean():.1f}% of the frame")

        sam_only = sam & ~exg
        exg_only = exg & ~sam
        s = (slice(None, None, 2), slice(None, None, 2))
        ax[r, 3].imshow(rgb[s])
        ov = np.zeros((*sam_only[s].shape, 4))
        ov[sam_only[s]] = [*matplotlib.colors.to_rgb(C_SAM_ONLY), .6]
        ov[exg_only[s]] = [*matplotlib.colors.to_rgb(C_EXG_ONLY), .6]
        ax[r, 3].imshow(ov)
        ax[r, 3].set_xticks([]); ax[r, 3].set_yticks([])
        ax[r, 3].set_title("difference\n"
                           f"SAM2 only (filled hole) {100*sam_only.mean():.1f}% · "
                           f"ExG only {100*exg_only.mean():.1f}%",
                           fontsize=9, loc="left", pad=4)

    fig.legend(handles=[Patch(color=C_EXG, label="ExG mask (magenta contour)"),
                        Patch(color=C_SAM, label="SAM2 mask (yellow contour)"),
                        Patch(color=C_SAM_ONLY, label="SAM2 only — filled hole (pot/soil/shadow)"),
                        Patch(color=C_EXG_ONLY, label="ExG only")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("ExG vs. SAM2 on the RGB photo  ·  no spectral mask, no indices",
                 fontsize=13, y=0.998)
    fig.tight_layout(rect=[0, 0.045, 1, 0.985])
    fig.savefig(paths.segmentation("figures") / "fig_exg_vs_sam2.png", dpi=112, bbox_inches="tight")
    plt.close(fig)
    print("  fig_exg_vs_sam2.png")


if __name__ == "__main__":
    # plant_03/07-14 shows well the rectangular hole of the pot; plant_01 is
    # dense canopy (little difference expected); plant_08/07-20 is the worst
    # case of spectral contamination in script 12, kept here to be able to
    # compare the same capture between figures.
    cases = [("plant_01", "2026-07-06"), ("plant_03", "2026-07-14"),
             ("plant_05", "2026-07-20"), ("plant_08", "2026-07-20")]
    figure(cases)

    rows = []
    for p in PLANTS:
        for v in VISITS:
            try:
                m, _ = fm.load(p, v)
            except Exception:
                continue
            exg, sam = m["prod_exg"], m["prod_sam2"]
            inter, union = (exg & sam).sum(), (exg | sam).sum()
            rows.append({"plant": p, "visit": v,
                         "pct_exg": 100 * exg.mean(), "pct_sam2": 100 * sam.mean(),
                         "pct_sam2_only": 100 * (sam & ~exg).mean(),
                         "pct_exg_only": 100 * (exg & ~sam).mean(),
                         "iou": inter / max(union, 1)})
    df = pd.DataFrame(rows)
    print(f"\naverage over {len(df)} captures:")
    print(df[["pct_exg", "pct_sam2", "pct_sam2_only", "pct_exg_only", "iou"]]
          .mean().round(3).to_string())
