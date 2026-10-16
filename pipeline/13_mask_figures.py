"""
13_mask_figures.py
==================
Figures of the comparison of segmentation models. Masks only: no
vegetation index is computed or drawn here.

It reads what 12_mask_evaluation.py left (npz per capture + CSV) and
rereads the JPG only to have real color as background, which is the only
thing on which a human can directly judge whether a pixel is leaf or tarp.

    fig_comparison_<plant>.png       ONE PER PLANT: its 3 missions x
                                     [real color, spectral, ExG, SAM2,
                                     disagreement], with metrics per panel
    fig_mask_metrics_<stage>.png     the methods in the four measures, in
                                     "production" and "raw" versions

The PRODUCTION masks are drawn -- the ones that go into the index
calculation. Up to the 12th round the RAW ones were drawn and the figures
kept showing an ExG prior to hole filling and NIR growth.

Removed in the 13th round: `fig_mascaras_zoom.png` (it already served its
purpose of proving the contamination of the spectral mask) and
`fig_mascaras_contacto.png` (the 24 captures in small size, superseded by
the per-plant figures, where each panel is large enough to judge a leaf
edge).

Palette: the accents of the report (moss/slate/rust) are not used, since
according to the validator they do not work as categories -- moss vs slate
gives dE=10.1 and moss vs rust collapses to 3.8 under protanopia. Here the
three categories are magenta, yellow and red-orange: NONE blue, because the
background tarp is blue and the fill would be confused with it; none green,
which is the color of the leaf.
"""

import glob
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.patches import Patch
from PIL import Image

import importlib.util

BASE = Path(__file__).parent
import sys
sys.path.insert(0, str(BASE))
import paths

DATA = paths.DATA

# None can be BLUE: the background tarp is blue and the fill would be
# confused with it -- exactly the color the mask must exclude. Nor green,
# which is the color of the leaf. Magenta / yellow / red-orange stand apart
# from both backgrounds and from each other.
C_SPEC, C_EXG, C_SAM = "#e0409f", "#ffd400", "#ff2e00"
PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]
METHODS = ["spectral", "exg", "sam2", "sam2_exg"]
# the PRODUCTION ones are those that really go into the index calculation
PROD_METHODS = ["spectral", "exg", "sam2"]
LABEL = {"spectral": "spectral (current)", "exg": "ExG on RGB",
         "sam2": "SAM2 on RGB", "sam2_exg": "SAM2 ∩ ExG"}


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _import(BASE / "11_rgb_mask.py", "mr")


def load(plant, visit):
    """Masks + real color, all in the MS frame."""
    z = np.load(paths.mask_npz(plant, visit))
    shape = tuple(z["shape"])
    n = shape[0] * shape[1]
    m = {k: np.unpackbits(z[k])[:n].astype(bool).reshape(shape)
         for k in z.files if k != "shape"}

    folder = DATA / plant / f"visit_{visit}"
    rgb = np.array(Image.open(sorted(glob.glob(str(folder / "*_D.JPG")))[0]).convert("RGB"))
    pref = Path(sorted(glob.glob(str(folder / "*_MS_NIR.TIF")))[0]).name.replace("_NIR.TIF", "")
    H, _ = mr.register_rgb_to_ms(rgb, tifffile.imread(str(folder / f"{pref}_G.TIF")))
    rgb_ms = cv2.warpPerspective(rgb, H, (shape[1], shape[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return m, rgb_ms


def paint(ax, rgb, mask=None, color=None, alpha=0.45, title="", sub=2):
    s = (slice(None, None, sub), slice(None, None, sub))
    ax.imshow(rgb[s])
    if mask is not None:
        c = matplotlib.colors.to_rgb(color)
        ov = np.zeros((*mask[s].shape, 4))
        ov[mask[s]] = [*c, alpha]
        ax.imshow(ov)
    ax.set_title(title, fontsize=9, loc="left", pad=4)
    ax.set_xticks([]); ax.set_yticks([])


# --------------------------------------------------------------------------
# FIGURE 1 - comparison on real color
# --------------------------------------------------------------------------

def comparison_figure(plant):
    """
    One figure PER PLANT: its 3 missions x the 3 methods, on real color.

    Change of the 13th round, at Victor's request. It used to be a single
    figure with 4 loose captures; now one is generated per plant with its 3
    visits. With 24 captures in a single plate each panel is too small to
    judge a leaf edge, which is exactly what must be visible here.

    The PRODUCTION masks are drawn (the ones that go into the index
    calculation), not the raw ones. Up to the 12th round these figures
    showed the raw ones, and that is why they kept reflecting a version of
    the ExG method prior to hole filling and NIR growth.
    """
    fig, ax = plt.subplots(len(VISITS), 5, figsize=(19.5, 4.1 * len(VISITS)))
    ax = np.atleast_2d(ax)

    for r, v in enumerate(VISITS):
        m, rgb = load(plant, v)
        background, leaf = m["ref_background"], m["ref_leaf"]
        nl = max(int(leaf.sum()), 1)

        paint(ax[r, 0], rgb, title=f"{plant} · M{r+1} ({v})\nreal color, no mask")
        for c, (key, label, color) in enumerate(
                [("spectral", "spectral", C_SPEC), ("exg", "ExG on RGB", C_EXG),
                 ("sam2", "SAM2 on RGB", C_SAM)], start=1):
            k = m[f"prod_{key}"]
            n = max(k.sum(), 1)
            paint(ax[r, c], rgb, k, color,
                  title=f"{label}\n{100*k.mean():.1f}% of the frame · "
                        f"tarp {100*(k & background).sum()/n:.2f}%\n"
                        f"recall {100*(k & leaf).sum()/nl:.0f}% · "
                        f"purity {100*(k & leaf).sum()/n:.0f}%")

        only_s = m["prod_spectral"] & ~m["prod_exg"]
        only_x = m["prod_exg"] & ~m["prod_spectral"]
        s = (slice(None, None, 2), slice(None, None, 2))
        ax[r, 4].imshow(rgb[s])
        ov = np.zeros((*only_s[s].shape, 4))
        ov[only_s[s]] = [*matplotlib.colors.to_rgb(C_SPEC), 0.55]
        ov[only_x[s]] = [*matplotlib.colors.to_rgb(C_EXG), 0.55]
        ax[r, 4].imshow(ov)
        ax[r, 4].set_xticks([]); ax[r, 4].set_yticks([])
        ax[r, 4].set_title("spectral vs ExG disagreement\n"
                           f"spectral only {100*only_s.mean():.1f}% · "
                           f"ExG only {100*only_x.mean():.1f}%",
                           fontsize=9, loc="left", pad=4)

    fig.legend(handles=[Patch(color=C_SPEC, label="spectral (historical method)"),
                        Patch(color=C_EXG, label="ExG on RGB (current method)"),
                        Patch(color=C_SAM, label="SAM2 on RGB")],
               loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.008))
    fig.suptitle(f"{plant} — PRODUCTION masks on real color, the 3 missions\n"
                 "tarp = background included · recall = % of unambiguous green captured · "
                 "purity = % of the mask that is unambiguous green",
                 fontsize=12.5, y=0.999, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0.018, 1, 0.965], h_pad=3.2)
    output = paths.segmentation("figures") / f"fig_comparison_{plant}.png"
    fig.savefig(output, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


# --------------------------------------------------------------------------
# FIGURE 2 - metrics summary
# --------------------------------------------------------------------------

def metrics_figure(df, stage="production"):
    """
    Summary of the four measures per method.

    `stage="production"` (default) measures the masks that really go into
    the index calculation; `stage="raw"` measures only the segmenter, with
    the shadow and specular filters disabled. Up to the 12th round this
    figure only existed in the raw version and that is why it showed an
    ExG prior to hole filling and NIR growth.
    """
    sub = df[df.stage == stage]
    methods = [m for m in METHODS if m in set(sub.method)]
    res = sub.groupby("method")[["contamination", "pct_safe_leaf", "recall"]].mean()
    g = sub.groupby(["method", "plant"])["px"]
    res["cv_area"] = ((g.std() / g.mean()).groupby("method").mean() * 100)
    res = res.loc[methods]
    cols = dict(zip(METHODS, [C_SPEC, C_EXG, C_SAM, "#7a5ea8"]))
    cols = [cols[m] for m in methods]

    panels = [
        ("contamination", "Tarp contamination\n(% of the mask that is blue background)", "lower is better"),
        ("pct_safe_leaf", "Purity\n(% of the mask that is unambiguous green)", "higher is better"),
        ("recall", "Recall\n(% of unambiguous green captured)", "higher is better"),
        ("cv_area", "Instability between visits\n(CV of the area of the same plant)", "lower is better"),
    ]
    n = len(methods)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
    for a, (col, title, note) in zip(ax, panels):
        v = res[col].values
        a.bar(range(n), v, color=cols, width=.68)
        for i, y in enumerate(v):
            a.text(i, y, f"{y:.3f}" if y < 0.1 else (f"{y:.2f}" if y < 1 else f"{y:.1f}"),
                   ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        a.set_xticks(range(n))
        a.set_xticklabels([LABEL[m].replace(" ", "\n", 1) for m in methods], fontsize=8.5)
        a.set_title(title, fontsize=10)
        a.text(.98, .96, note, transform=a.transAxes, ha="right", va="top",
               fontsize=8, style="italic", color="#555")
        a.set_ylim(0, max(v) * 1.25)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=.25)
    fig.suptitle(f"Segmentation models against an independent color reference  ·  "
                 f"24 captures  ·  {stage.upper()} masks", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    output = paths.segmentation("figures") / f"fig_mask_metrics_{stage}.png"
    fig.savefig(output, dpi=115, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


if __name__ == "__main__":
    df = pd.read_csv(paths.segmentation("tables") / "mask_evaluation.csv")
    print("Mask comparison figures\n")
    for plant in PLANTS:
        comparison_figure(plant)
    print()
    metrics_figure(df, "production")
    metrics_figure(df, "raw")

    prod = df[df.stage == "production"]
    print("\n--- PRODUCTION summary (what goes into the index calculation) ---")
    print(prod.groupby("method")[["pct_frame", "contamination",
                                  "pct_safe_leaf", "recall"]].mean().round(2).to_string())
