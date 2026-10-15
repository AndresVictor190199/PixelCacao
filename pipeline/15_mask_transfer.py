"""
15_mask_transfer.py
===================
Visualizes and audits the step that takes the mask from the RGB frame to
the multispectral frame -- the link on which ALL the analysis with the
"exg" or "sam2" mask depends, and which until now was only described in
text.

WHICH TRANSFORMATION IS APPLIED, EXACTLY
----------------------------------------
It is NOT a pixel shift to compensate for the separation between lenses.
It is a full HOMOGRAPHY (8 degrees of freedom) estimated with SIFT + RANSAC
on the content of each pair of images:

    [x_rgb]       [ h00 h01 h02 ] [x_ms]
    [y_rgb]  ~    [ h10 h11 h12 ] [y_ms]
    [  1  ]       [ h20 h21  1  ] [  1 ]

Measured on these captures, the matrix contains:
    scale       1.52 - 2.05   <- the DOMINANT component, not a shift
    rotation    -2.8 to +2.5 degrees
    translation 129 - 500 px
    perspective ~2e-5 (small but non-zero)

The dominant component is the SCALE, not the translation, because the two
sensors are not just shifted: they have DIFFERENT fields of view. The MS
frame (2592x1944) covers approx. 84 % of the width of the RGB (5280x3956).
A pure shift could never align them.

WHY IT IS ESTIMATED PER IMAGE AND NOT FIXED ONCE
------------------------------------------------
One might think it is enough to measure the geometry once (they are the
same two lenses in all captures). It is not enough, and the reason is in
the scene: a homography describes exactly the mapping of ONE plane. Here
there are two different depths -- the tarp at the back and the leaves
10-30 cm closer to the camera -- and with two sensors about 3 cm apart
there is parallax between them. The homography that RANSAC fits is a
compromise that depends on which plane the SIFT points of that capture
fell on.

That explains why the fitted scale varies between captures (1.52 to 2.05)
when the optics are fixed: in Mission 3 the tarp has more usable texture
(295 inliers on average against 46 in Mission 2), so the points fall more
on the background and the homography fits the plane of the tarp.

PRACTICAL CONSEQUENCE, and it is the honest limitation of this step: the
transferred mask is exact on the plane where the points fell, and it
carries a residual error of a few pixels on objects at another depth.
That is why `mask_from_rgb()` erodes the edge 7 px before using it: it is
not a whim, it is the margin that absorbs that residual.

Outputs (in outputs/segmentation/):
    figures/<method>/fig_mask_transfer.png        the full journey
    figures/<method>/fig_raw_vs_production.png    intermediate vs. the one used
    figures/<method>/fig_bands_<plant>.png        ONE PER PLANT: its 3
                                            missions on the 4 bands + RGB
    tables/<method>/registration_quality.csv   per-capture control of the 24
    tables/<method>/contrast_by_band.csv       inside/outside contrast per band

Figures and tables go to a SUBFOLDER PER SEGMENTER (13th round): all of
them depend on which mask is used, and without separating them it was easy
to look at a SAM2 one believing it was ExG -- worse still, running this
script with `sam2` silently overwrote the `exg` CSVs, because they shared
a name. The ones that COMPARE methods with each other (scripts 13 and 14)
stay in plain `figures/` and `tables/`, because they belong to none.
"""

import glob
import importlib.util
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr = _import(BASE / "11_rgb_mask.py", "mr")
seg = _import(BASE / "02_mask_and_indices.py", "seg")

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]

C_MASK = "#ff2fa6"        # magenta: visible on blue tarp and on green leaf
C_FRAME = "#ffd400"       # yellow: the quadrilateral of the MS frame on the RGB
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2,
    "font.size": 9, "figure.dpi": 130,
})


def decompose(H):
    """
    Splits the homography into its interpretable components.

    The upper-left 2x2 submatrix carries scale and rotation; the third
    column, the translation; the third ROW, the perspective (0 in a pure
    affine transformation).
    """
    A = H[:2, :2]
    return {
        "scale_x": float(np.hypot(A[0, 0], A[1, 0])),
        "scale_y": float(np.hypot(A[0, 1], A[1, 1])),
        "rotation_deg": float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
        "translation_x": float(H[0, 2]),
        "translation_y": float(H[1, 2]),
        "perspective": float(np.hypot(H[2, 0], H[2, 1])),
    }


def _n8(x):
    """Normalizes a band to 0-255 clipping tails, so it can be drawn."""
    lo, hi = np.nanpercentile(x, [2, 98])
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


def _window_with_most_edge(mask, side=340):
    """
    Finds the crop with the most mask edge, which is where the alignment
    can be judged: in the center of a leaf any shift is invisible, at the
    edge it shows immediately.
    """
    k = np.ones((3, 3), np.uint8)
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, k)
    integral = cv2.integral(edge.astype(np.float32))
    h, w = mask.shape
    best, pos = -1, (h // 2, w // 2)
    for y in range(0, h - side, side // 2):
        for x in range(0, w - side, side // 2):
            s = (integral[y + side, x + side] - integral[y, x + side]
                 - integral[y + side, x] + integral[y, x])
            if s > best:
                best, pos = s, (y, x)
    y, x = pos
    return slice(y, y + side), slice(x, x + side)


def load_capture(plant, visit, method="exg"):
    """
    Everything needed to draw the journey of one capture.

    Returns TWO masks in the MS frame, and the distinction matters:
      m_raw  -- only geometric transfer. It is an INTERMEDIATE step.
      m_prod -- the one really used to compute indices: the raw one plus
                7 px erosion, shadow filter (NIR percentile 15) and
                specular reflection filter.

    Measured on the 24 captures, the difference between the two is huge
    and that is why the production one must be drawn: the raw one carries
    14.6 % of pixels that are NOT leaf (according to Otsu on NIR), the
    production one 0.7 %, with 18 of 24 captures exactly at 0.0 %. The
    shadow filter removes exactly the dark pixels that the residual
    misalignment brings in.
    """
    folder = paths.DATA / plant / f"visit_{visit}"
    rgb = np.array(Image.open(sorted(glob.glob(str(folder / "*_D.JPG")))[0]).convert("RGB"))
    pref = Path(sorted(glob.glob(str(folder / "*_MS_NIR.TIF")))[0]).name.replace("_NIR.TIF", "")
    band_g = tifffile.imread(str(folder / f"{pref}_G.TIF"))
    cube = np.load(paths.cube(plant, visit))

    H, inliers = mr.register_rgb_to_ms(rgb, band_g)
    m_rgb = (mr.segment_rgb_exg(rgb) if method == "exg"
             else mr.segment_rgb_sam2(rgb)[0])
    m_raw = mr.transfer_mask(m_rgb, H, cube.shape[:2])
    m_prod, _ = mr.mask_from_rgb(folder, pref, cube, method=method)
    return rgb, cube, H, inliers, m_rgb, m_raw, m_prod


def figure(cases, method="exg"):
    fig, axes = plt.subplots(len(cases), 4, figsize=(18.5, 4.6 * len(cases)))
    axes = np.atleast_2d(axes)

    for r, (plant, visit) in enumerate(cases):
        rgb, cube, H, inliers, m_rgb, m_raw, m_ms = load_capture(plant, visit, method)
        d = decompose(H)
        nir = _n8(cube[..., seg.IDX["NIR"]])

        # -- 1. native RGB, with the mask and with the projected MS frame
        s = (slice(None, None, 4), slice(None, None, 4))
        ax = axes[r, 0]
        ax.imshow(rgb[s])
        ov = np.zeros((*m_rgb[s].shape, 4))
        ov[m_rgb[s]] = [*matplotlib.colors.to_rgb(C_MASK), 0.42]
        ax.imshow(ov)
        corners = np.float32([[0, 0], [cube.shape[1], 0],
                              [cube.shape[1], cube.shape[0]], [0, cube.shape[0]]]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(corners, H).reshape(-1, 2) / 4
        ax.plot(*np.append(proj, proj[:1], axis=0).T, color=C_FRAME, lw=2.4)
        ax.set_title(f"{plant} · {visit}\n① mask on the native RGB (5280×3956)\n"
                     f"yellow = where the MS frame falls", fontsize=9, loc="left")

        # -- 2. the destination: NIR band of the MS cube, without mask
        ax = axes[r, 1]
        ax.imshow(nir, cmap="gray")
        ax.set_title(f"② destination: MS cube (2592×1944), NIR band\n"
                     f"registration: {inliers} inliers · scale {d['scale_x']:.2f}×{d['scale_y']:.2f} · "
                     f"rot {d['rotation_deg']:+.1f}°", fontsize=9, loc="left")

        # -- 3. the already transferred mask, on top of the NIR
        ax = axes[r, 2]
        ax.imshow(nir, cmap="gray")
        ov = np.zeros((*m_ms.shape, 4))
        ov[m_ms] = [*matplotlib.colors.to_rgb(C_MASK), 0.40]
        ax.imshow(ov)
        cont, _ = cv2.findContours(m_ms.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for c in cont:
            c = c.reshape(-1, 2)
            if len(c) > 2:
                ax.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]),
                        color=C_MASK, lw=1.0)
        # CAREFUL: this panel draws the PRODUCTION mask, not the merely
        # transferred one. Labeling it wrong is what led to a mistaken
        # diagnosis in the 10th round -- the intermediate step carries
        # 14.6 % non-leaf that the later filters remove.
        ax.set_title(f"③ FINAL production mask — {100*m_ms.mean():.1f}% of the frame\n"
                     f"transferred + leaf holes + NIR growth\n"
                     f"+ 7 px erosion + adaptive shadow + specular",
                     fontsize=9, loc="left")

        # -- 4. zoom on the edge: the test of whether the registration is good
        rec = _window_with_most_edge(m_ms)
        ax = axes[r, 3]
        ax.imshow(nir[rec], cmap="gray")
        for c in cont:
            c = c.reshape(-1, 2)
            cc = c - np.array([rec[1].start, rec[0].start])
            inside = ((cc[:, 0] >= 0) & (cc[:, 0] < rec[1].stop - rec[1].start) &
                      (cc[:, 1] >= 0) & (cc[:, 1] < rec[0].stop - rec[0].start))
            if inside.sum() > 2:
                ax.plot(cc[inside, 0], cc[inside, 1], ".", color=C_MASK, ms=1.6)
        ax.set_title("④ zoom on the edge — does the contour fall on\nthe real leaf edge in NIR?",
                     fontsize=9, loc="left")

        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    fig.suptitle("How the mask travels from the RGB to the multispectral cube  ·  "
                 f"segmenter: {method}", fontsize=13, y=0.995, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    output = paths.segmentation("figures", method) / "fig_mask_transfer.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output}")


def raw_vs_production_figure(cases, method="exg"):
    """
    Contrasts the intermediate step against the real mask, on NIR.

    It exists because the first version of this script drew the RAW mask
    and that led to a mistaken diagnosis: dark background was seen inside
    the contour and it looked like contamination of the result. It is not
    -- those pixels are removed by the shadow filter afterwards. Measured:
    14.6 % non-leaf in the raw one against 0.7 % in the production one.
    """
    fig, axes = plt.subplots(len(cases), 3, figsize=(14.5, 4.5 * len(cases)))
    axes = np.atleast_2d(axes)
    for r, (plant, visit) in enumerate(cases):
        _, cube, _, _, _, m_raw, m_prod = load_capture(plant, visit, method)
        nirf = cube[..., seg.IDX["NIR"]]
        nir = _n8(nirf)
        from skimage.filters import threshold_otsu
        is_leaf = np.nan_to_num(nirf, nan=0) > threshold_otsu(nirf[np.isfinite(nirf)])
        rec = _window_with_most_edge(m_prod, side=420)

        for c, (m, lbl) in enumerate([(m_raw, "① RAW (transfer only)"),
                                      (m_prod, "② PRODUCTION (the one used)")]):
            ax = axes[r, c]
            ax.imshow(nir[rec], cmap="gray")
            ov = np.zeros((*m[rec].shape, 4))
            ov[m[rec]] = [*matplotlib.colors.to_rgb(C_MASK), 0.45]
            ax.imshow(ov)
            nl = 100 * (m & ~is_leaf).sum() / max(m.sum(), 1)
            ax.set_title(f"{plant} · {visit}\n{lbl}\nnon-leaf inside: {nl:.1f}%",
                         fontsize=9, loc="left")

        # what exactly the filters removed
        ax = axes[r, 2]
        ax.imshow(nir[rec], cmap="gray")
        removed = (m_raw & ~m_prod)[rec]
        ov = np.zeros((*removed.shape, 4))
        ov[removed] = [1, 0.27, 0, 0.6]
        ax.imshow(ov)
        ax.set_title("③ what erosion + shadow + specular remove\n"
                     "(orange: falls on dark background, not on leaf)",
                     fontsize=9, loc="left")
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    fig.suptitle("Intermediate mask vs. production mask, on NIR",
                 fontsize=12.5, y=0.995, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    output = paths.segmentation("figures", method) / "fig_raw_vs_production.png"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output}")


def bands_figure_per_plant(plant, method="exg"):
    """
    ONE FIGURE PER PLANT: its 3 missions on RGB + the 4 MS bands.

    Why one per plant and not the 24 together (decision of the 13th round,
    at Victor's request): with 24 rows x 5 columns each panel is too small
    to judge whether the contour falls on the edge of the leaf, which is
    exactly what must be visible. Per plant there are 3 rows and each panel
    keeps useful resolution.

    Why look at the FOUR bands and not only NIR: the mask is computed once
    and applied to all four, but those bands were co-registered with each
    other with ECC in script 01, and that registration came out weak for G
    and R (correlation 0.34-0.43, below the 0.5 threshold the script itself
    flags). If the misalignment were serious, the mask would fall well on
    NIR and badly on G/R, and every index mixing bands would inherit the
    error.

    Each panel carries its metrics: % of the frame, tarp included, recall
    of unambiguous green, purity, and the inside/outside contrast of that
    band.
    """
    bands = ["G", "R", "RE", "NIR"]
    fig, axes = plt.subplots(len(VISITS), 5, figsize=(20.5, 4.4 * len(VISITS)))
    axes = np.atleast_2d(axes)

    for r, visit in enumerate(VISITS):
        rgb, cube, H, inliers, _, _, m = load_capture(plant, visit, method)
        rgb_ms = cv2.warpPerspective(rgb, H, (cube.shape[1], cube.shape[0]),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
        Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        green = (Hh >= 25) & (Hh <= 90) & (S > 50) & (V > 30)
        tarp = (Hh >= 100) & (Hh <= 135) & (S > 50)
        pot = ((S < 50) & (V < 110)) | ((Hh < 25) & (S > 50))
        n = max(int(m.sum()), 1)
        ng = max(int(green.sum()), 1)
        s = (slice(None, None, 2), slice(None, None, 2))

        axes[r, 0].imshow(rgb_ms[s])
        ov = np.zeros((*m[s].shape, 4))
        ov[m[s]] = [*matplotlib.colors.to_rgb(C_MASK), 0.35]
        axes[r, 0].imshow(ov)
        axes[r, 0].set_title(
            f"{plant} · M{r+1} ({visit})  —  registered RGB\n"
            f"{100*m.mean():.1f}% of the frame · {int(m.sum()):,} px · {inliers} inliers\n"
            f"tarp {100*(m & tarp).sum()/n:.2f}% · pot {100*(m & pot).sum()/n:.2f}% · "
            f"recall {100*(m & green).sum()/ng:.0f}% · purity {100*(m & green).sum()/n:.0f}%",
            fontsize=8.5, loc="left")

        for c, band in enumerate(bands, start=1):
            b = cube[..., seg.IDX[band]]
            inside, outside = np.nanmedian(b[m]), np.nanmedian(b[~m])
            contrast = (inside - outside) / (inside + outside + 1e-12)
            nan_inside = 100 * np.isnan(b)[m].sum() / n
            ax = axes[r, c]
            ax.imshow(_n8(b)[s], cmap="gray")
            ov = np.zeros((*m[s].shape, 4))
            ov[m[s]] = [*matplotlib.colors.to_rgb(C_MASK), 0.32]
            ax.imshow(ov)
            ax.set_title(f"band {band}\ninside/outside contrast: {contrast:+.3f}\n"
                         f"saturated inside the mask: {nan_inside:.1f}%",
                         fontsize=8.5, loc="left")
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])

    fig.suptitle(
        f"{plant} — the same mask on the 4 multispectral bands  ·  "
        f"segmenter: {method}\n"
        "positive contrast in all four because the tarp is BLUE and the sensor has no "
        "blue band.  R is the weakest: that is where chlorophyll absorbing red shows.\n"
        "«saturated» is Problem B — the RE band saturates in most of the leaf pixels",
        fontsize=12, y=0.999, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    output = paths.segmentation("figures", method) / f"fig_bands_{plant}.png"
    fig.savefig(output, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


def contrast_by_band(method="exg"):
    """Inside/outside contrast of the mask in each band, the 24 captures."""
    rows = []
    for plant in PLANTS:
        for visit in VISITS:
            try:
                _, cube, _, _, _, _, m = load_capture(plant, visit, method)
            except Exception:
                continue
            row = {"plant": plant, "visit": visit}
            for band in ["G", "R", "RE", "NIR"]:
                b = cube[..., seg.IDX[band]]
                d, f = np.nanmedian(b[m]), np.nanmedian(b[~m])
                row[f"contrast_{band}"] = (d - f) / (d + f + 1e-12)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(paths.segmentation("tables", method) / "contrast_by_band.csv",
              index=False)
    return df


def audit_the_24(method="exg"):
    """
    Quality control of the registration in the 24 captures.

    Each row measures, for one capture: the geometry of the registration,
    the balance between the raw and the production mask, and the contrast
    it achieves.

    ON THE LEAF REFERENCE, and this matters: the UNAMBIGUOUS GREEN of the
    RGB (HSV H 25-90, S>50, V>30) brought to the MS frame is used, the same
    reference validated in the fifth round. "NIR > Otsu" is NOT used, which
    looks like the natural option but is contaminated: in Mission 1 the
    Otsu threshold on NIR classifies as leaf 37-56 % of the frame when the
    real green is 8-18 % -- it brings in the tarp, because with diffuse
    light the tarp is also bright in NIR and the histogram is not bimodal.
    In M2/M3 the ratio is ~1.0 and there it would work. It was discarded
    for not being reliable in the three missions alike.

    `ndvi_separation` = median NDVI inside the mask minus outside. It is
    NOT a clean measure of registration quality by itself: it also depends
    on the intrinsic leaf-tarp contrast of that mission, which in Mission 1
    is almost nil (NDVI tarp 0.697 vs leaf 0.715, see CLAUDE.md). It serves
    to detect gross failures -- if a capture gave separation ~0 or
    negative, the mask would be falling in the wrong place.
    """
    rows = []
    for plant in PLANTS:
        for visit in VISITS:
            try:
                rgb, cube, H, inliers, m_rgb, m_raw, m_ms = load_capture(plant, visit, method)
            except Exception as e:
                print(f"  {plant} {visit}: ERROR -> {e}")
                continue
            ndvi = seg.compute_indices(cube)["NDVI"]

            # color reference in the MS frame
            rgb_ms = cv2.warpPerspective(rgb, H, (cube.shape[1], cube.shape[0]),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            hsv = cv2.cvtColor(rgb_ms, cv2.COLOR_RGB2HSV)
            Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            green = (Hh >= 25) & (Hh <= 90) & (S > 50) & (V > 30)
            tarp = (Hh >= 100) & (Hh <= 135) & (S > 50)

            row = {"plant": plant, "visit": visit, "inliers": inliers,
                   "pct_frame_raw": 100 * m_raw.mean(),
                   "pct_frame_prod": 100 * m_ms.mean()}
            row.update(decompose(H))
            # what the filters keep, what they recover, what they contaminate
            row["kept_from_raw_pct"] = 100 * m_ms.sum() / max(m_raw.sum(), 1)
            row["green_recall_pct"] = 100 * (m_ms & green).sum() / max(green.sum(), 1)
            row["tarp_inside_pct"] = 100 * (m_ms & tarp).sum() / max(m_ms.sum(), 1)
            row["tarp_inside_raw_pct"] = 100 * (m_raw & tarp).sum() / max(m_raw.sum(), 1)
            row["ndvi_inside"] = float(np.nanmedian(ndvi[m_ms]))
            row["ndvi_outside"] = float(np.nanmedian(ndvi[~m_ms]))
            row["ndvi_separation"] = row["ndvi_inside"] - row["ndvi_outside"]
            rows.append(row)
            print(f"  {plant} {visit}: inliers={inliers:>3}  scale={row['scale_x']:.2f}  "
                  f"kept={row['kept_from_raw_pct']:.0f}%  "
                  f"green_recall={row['green_recall_pct']:.0f}%  "
                  f"tarp={row['tarp_inside_pct']:.2f}%")
    df = pd.DataFrame(rows)
    path = paths.segmentation("tables", method) / "registration_quality.csv"
    df.to_csv(path, index=False)
    print(f"\n{path}  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "exg"
    print(f"RGB -> MS mask transfer  (segmenter: {method})\n")

    # one capture per mission: it makes visible that the fitted scale changes
    cases = [("plant_03", "2026-07-06"), ("plant_03", "2026-07-14"),
             ("plant_03", "2026-07-20")]
    figure(cases, method)
    raw_vs_production_figure(cases, method)

    print("\nOne bands figure per plant...")
    for plant in PLANTS:
        bands_figure_per_plant(plant, method)

    # inside/outside contrast per band: up to the 14th round this table was
    # generated by hand and the __main__ did not emit it, so it existed for
    # exg and not for sam2. Every file in outputs/ must be regenerable.
    print("\nContrast by band...")
    print(contrast_by_band(method)
          [["contrast_G", "contrast_R", "contrast_RE", "contrast_NIR"]]
          .mean().round(3).to_string())

    print("\nAuditing the 24 captures...")
    df = audit_the_24(method)
    df["mission"] = df.visit.map({v: i + 1 for i, v in enumerate(VISITS)})
    print("\n--- per mission ---")
    print(df.groupby("mission")[["inliers", "scale_x", "kept_from_raw_pct",
                                 "green_recall_pct", "tarp_inside_raw_pct",
                                 "tarp_inside_pct"]].mean().round(2).to_string())
    print("\n  tarp_inside_raw_pct -> tarp_inside_pct is what the filters of\n"
          "  erosion + shadow + specular contribute on the already transferred mask.")
