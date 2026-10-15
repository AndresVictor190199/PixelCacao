"""
make_figures.py -- figures for the extended abstract (plant_01).

  fig1_sam2_masks_plant01_M1-M4   real color (top) and production SAM2 mask
                                  (bottom) for the four missions of plant_01
  fig3_sam2_mask_purple_plant01_M2  the production SAM2 mask of plant_01 M2
                                  (2026-07-14) in the magenta/purple style of
                                  script 15, cropped like fig 2

  fig2_baseline_severity_mask01_M2  the script 20 map of mask_01 M2
                                  (outputs/baseline_severity_m1/maps/Nacional/
                                  mask_01/...), rebuilt with the functions of
                                  script 20 without the "(This Mask)" wording;
                                  its numbers are checked against the CSV

Everything is read from the outputs of the pipeline (no segmentation is
recomputed): the `prod_sam2` layer of outputs/segmentation/masks/*.npz, the
same mask that scripts 19-21 use. M1-M3 masks live in the MS frame, so the
RGB photo is registered to it (SIFT + RANSAC, 11_rgb_mask); M4 is RGB only
and its mask is already in the native RGB frame (script 22).

Metrics in the titles follow scripts 12/13/15: tarp = % of the mask that is
blue tarp, recall = % of the unambiguous green captured, purity = % of the
mask that is unambiguous green (HSV reference of script 12).

Run from anywhere:  python deliverables/extended_abstract/make_figures.py
"""
import glob
import importlib.util
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import tifffile
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).parent
PIPE = OUT.parents[1] / "pipeline"
sys.path.insert(0, str(PIPE))
import paths  # noqa: E402


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _import(PIPE / "11_rgb_mask.py", "mr")

PLANT = "plant_01"
VISITS = {"M1": "2026-07-06", "M2": "2026-07-14", "M3": "2026-07-20", "M4": "2026-08-04"}
C_SAM = "#ff2e00"      # SAM2 color of script 13
C_PURPLE = "#ff2fa6"   # mask color of script 15 (reads purple over green leaf)
DPI = 300
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


# --------------------------------------------------------------------------
def color_reference(rgb):
    """Safe background / safe leaf, identical to 12_mask_evaluation.color_reference."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    background = (H >= 100) & (H <= 135) & (S > 50)
    leaf = (H >= 25) & (H <= 90) & (S > 50) & (V > 30)
    return background, leaf


def load(plant, visit):
    """(rgb in the frame of the mask, prod_sam2 mask, inliers or None)."""
    z = np.load(paths.mask_npz(plant, visit))
    shape = tuple(int(x) for x in z["shape"])
    n = shape[0] * shape[1]
    mask = np.unpackbits(z["prod_sam2"])[:n].astype(bool).reshape(shape)
    folder = paths.DATA / plant / f"visit_{visit}"
    rgb = np.array(Image.open(sorted(glob.glob(str(folder / "*_D.JPG")))[0]).convert("RGB"))
    g = sorted(glob.glob(str(folder / "*_MS_G.TIF")))
    if not g:                                   # M4: RGB only, mask in the native frame
        assert rgb.shape[:2] == shape, (rgb.shape, shape)
        return rgb, mask, None
    H, inliers = mr.register_rgb_to_ms(rgb, tifffile.imread(g[0]))
    rgb_ms = cv2.warpPerspective(rgb, H, (shape[1], shape[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return rgb_ms, mask & (rgb_ms.sum(2) > 0), inliers


def metrics(rgb, mask):
    background, leaf = color_reference(rgb)
    n, nl = max(int(mask.sum()), 1), max(int(leaf.sum()), 1)
    return {"tarp": 100 * (mask & background).sum() / n,
            "recall": 100 * (mask & leaf).sum() / nl,
            "purity": 100 * (mask & leaf).sum() / n,
            "frame": 100 * mask.mean(), "px": int(mask.sum())}


def crop_box(mask, margin_frac=0.06, aspect=4 / 3):
    """Bounding box of the mask (0.5-99.5 percentiles: ignores stray pixels)
    + margin, widened to a fixed aspect (w/h)."""
    ys, xs = np.nonzero(mask)
    h_img, w_img = mask.shape
    y0, y1 = (int(v) for v in np.percentile(ys, [0.5, 99.5]))
    x0, x1 = (int(v) for v in np.percentile(xs, [0.5, 99.5]))
    pad = int(margin_frac * max(y1 - y0, x1 - x0))
    y0, y1, x0, x1 = y0 - pad, y1 + pad, x0 - pad, x1 + pad
    h, w = y1 - y0, x1 - x0
    if w / h < aspect:
        extra = int(h * aspect) - w; x0 -= extra // 2; x1 += extra - extra // 2
    else:
        extra = int(w / aspect) - h; y0 -= extra // 2; y1 += extra - extra // 2
    # shift inside the image keeping the size whenever possible
    if x0 < 0: x1 -= x0; x0 = 0
    if y0 < 0: y1 -= y0; y0 = 0
    if x1 > w_img: x0 -= x1 - w_img; x1 = w_img
    if y1 > h_img: y0 -= y1 - h_img; y1 = h_img
    return max(0, y0), min(h_img, y1), max(0, x0), min(w_img, x1)


def overlay(rgb, mask, color, alpha):
    out = rgb.astype(np.float32)
    c = np.array(matplotlib.colors.to_rgb(color), np.float32) * 255
    out[mask] = (1 - alpha) * out[mask] + alpha * c
    return out.clip(0, 255).astype(np.uint8)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=0.05,
                    facecolor="white")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


# --------------------------------------------------------------------------
def figure1(data):
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.3))
    for c, (mis, visit) in enumerate(VISITS.items()):
        rgb, mask, _ = data[mis]
        y0, y1, x0, x1 = crop_box(mask)
        k = metrics(rgb, mask)
        frame = "RGB only" if mis == "M4" else "RGB"
        ax[0, c].imshow(rgb[y0:y1, x0:x1])
        ax[0, c].set_title(f"{mis} · {visit}  ({frame})", fontsize=11, loc="left", pad=5)
        ax[1, c].imshow(overlay(rgb, mask, C_SAM, 0.45)[y0:y1, x0:x1])
        for a in ax[:, c]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("Real color", fontsize=12)
    ax[1, 0].set_ylabel("SAM2 mask", fontsize=12)
    fig.legend(handles=[Patch(color=C_SAM, label="SAM2 production mask on RGB")],
               loc="lower center", frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Plant 01 (Nacional, control): SAM2 segmentation on RGB across the four missions",
                 fontsize=13, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965), h_pad=1.2, w_pad=0.6)
    save(fig, "fig1_sam2_masks_plant01_M1-M4")


def figure3(data):
    rgb, mask, inliers = data["M2"]
    ys, xs = np.nonzero(mask)          # same crop as the script 20 map (fig 2): bbox +/- 60 px
    y0, y1 = max(0, ys.min() - 60), min(mask.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(mask.shape[1], xs.max() + 61)
    background, leaf = color_reference(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    pot = ((hsv[..., 1] < 50) & (hsv[..., 2] < 110)) | ((hsv[..., 0] < 25) & (hsv[..., 1] > 50))
    k = metrics(rgb, mask)
    k_pot = 100 * (mask & pot).sum() / max(int(mask.sum()), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.imshow(overlay(rgb, mask, C_PURPLE, 0.35)[y0:y1, x0:x1])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Plant 01 · M2 (2026-07-14): SAM2 mask on registered RGB\n"
                 f"{k['frame']:.1f}% of the frame · {k['px']:,} px · {inliers} inliers\n"
                 f"tarp {k['tarp']:.2f}% · pot {k_pot:.2f}% · recall {k['recall']:.0f}% · "
                 f"purity {k['purity']:.0f}%", fontsize=10.5, loc="left")
    fig.tight_layout()
    save(fig, "fig3_sam2_mask_purple_plant01_M2")


def figure2():
    """
    The script 20 map of mask_01 M2, rebuilt with the SAME functions of script 20
    (registration, per-capture seeded rarefaction, M1 baseline, Delta E
    classification), only without the "(This Mask)" wording and at 300 dpi.
    The numbers are checked against the official CSV of script 20.
    """
    import pandas as pd
    s20 = _import(PIPE / "20_baseline_severity.py", "s20")
    mid, layer = "mask_01", "prod_sam2"
    caps = {v: (jpg, g, npz) for p, v, jpg, g, npz in s20.list_captures() if p == "plant_01"}
    csv = pd.read_csv(paths.OUTPUTS / "baseline_severity_m1" / "tables" /
                      "baseline_severity_comparison_masks.csv").set_index("Capture")
    prep = {}
    for mis in ("M1", "M2"):
        visit = VISITS[mis]
        cap = f"{mid}_{visit}"
        rgb, msk, inl, _ = s20.prepare_capture(*caps[visit], layer)
        n_target = int(csv.loc[cap, "L1_Total_Pixels"])          # N of the Nacional group
        prep[mis] = (rgb, s20.rarefy(msk, n_target, cap), int(msk.sum()))
    centroids, bl = s20.extract_plant_baseline(mid, prep["M1"][0], prep["M1"][1])
    rgb_ms, mask, n_full = prep["M2"]
    classes, _, _ = s20.classify(rgb_ms, mask, centroids)
    n_dam = int(np.count_nonzero((classes["chlorosis"] | classes["necrosis"]) & mask))
    n_tot = int(mask.sum())
    sev = 100.0 * n_dam / n_tot

    cap = f"{mid}_{VISITS['M2']}"
    ref = csv.loc[cap]
    check = {"damaged": (n_dam, int(ref["L1_Damaged_Pixels"])),
             "total": (n_tot, int(ref["L1_Total_Pixels"])),
             "full mask": (n_full, int(ref["L1_Full_Mask_Pixels"])),
             "green hex": (bl["Green_Hex"], ref["BL_Hex_Green"])}
    for k, (a, b) in check.items():
        print(f"    check {k}: figure {a} | CSV {b} | {'OK' if a == b else 'DIFFERENT'}")

    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - 60), min(mask.shape[0], ys.max() + 61)
    x0, x1 = max(0, xs.min() - 60), min(mask.shape[1], xs.max() + 61)
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.2))
    axs[0].imshow(rgb_ms[y0:y1, x0:x1])
    axs[0].set_title("Real color (RGB registered to the MS frame)", fontsize=10, color=s20.INK)
    axs[1].imshow(s20.class_map(rgb_ms, mask, classes)[y0:y1, x0:x1], interpolation="nearest")
    axs[1].set_title("Class = closest centroid of the M1 baseline\n"
                     f"{n_tot:,} px evaluated = uniform rarefaction of {n_full:,} "
                     f"({100 * n_tot / n_full:.1f} %)", fontsize=10, color=s20.INK)
    s20.legend(axs[1], classes, n_tot, bl)
    s20.info_box(axs[1], ["M1 Baseline:",
                          f"  Green [{bl['Green_Hex']}] | Yellow [{bl['Yellow_Hex']}]",
                          f"  Brown [{bl['Brown_Hex']}]",
                          f"Damaged Pixels: {n_dam:,}", f"Total: {n_tot:,}",
                          f"Severity: {sev:.2f} %",
                          f"= {n_dam:,} / {n_tot:,} × 100",
                          f"damaged = chlorosis {int(classes['chlorosis'].sum()):,}",
                          f"        + necrosis  {int(classes['necrosis'].sum()):,}"], fontsize=8.5)
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"{cap} (M2) -- group Nacional\n"
                 f"M1 Baseline: Green [{bl['Green_Hex']}] | Yellow [{bl['Yellow_Hex']}] | "
                 f"Brown [{bl['Brown_Hex']}]\n"
                 f"Damaged Pixels: {n_dam:,} | Total: {n_tot:,} | Severity: {sev:.2f}%",
                 fontsize=10.5, color=s20.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_baseline_severity_mask01_M2.{ext}", dpi=DPI, facecolor="white",
                    bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("  fig2_baseline_severity_mask01_M2.png / .pdf")


if __name__ == "__main__":
    figure2()
    data = {}
    for mis, visit in VISITS.items():
        data[mis] = load(PLANT, visit)
        rgb, mask, inl = data[mis]
        print(f"{PLANT} {mis} {visit}: mask {int(mask.sum()):,} px, frame {mask.shape}, inliers {inl}")
    figure1(data)
    figure3(data)
