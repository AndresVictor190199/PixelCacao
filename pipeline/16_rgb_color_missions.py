"""
16_rgb_color_missions.py
========================
Colorimetric comparison of the 8 plants in the FOUR missions, using ONLY
the RGB photo.

WHY IT EXISTS
-------------
The vegetation index analysis (scripts 01-15) covers 3 missions, not 4: on
2026-08-04 only the RGB photos were saved to the SD card, without the 4
multispectral bands, so there is no cube and neither GNDVI nor CI_RE can be
computed for that date. Mission 4 was left out of the whole quantitative
study.

But when reviewing the RGB photos it was found that **the strongest
discoloration of the whole experiment happens precisely between Mission 3
(07-20) and Mission 4 (08-04)** -- a 15-day window the study never
measured. Several plants go from green canopy to 40-60 % dry/necrotic
leaf. That is: the verdict "no chlorophyll-cadmium relationship is
detected" describes a 2-week window in which the plants were still green,
not the full arc of the experiment.

This script closes that gap with the only thing that exists for the 4
dates: visible color. It does not replace GNDVI (there is no NIR, no
calibrated reflectance), but it allows two things that could not be done
before:

  1. Quantify the M1->M4 discoloration plant by plant, with Mission 4
     included.
  2. Contrast RGB colorimetry against GNDVI in M1-M3, where both exist. If
     visible color does not move in M1-M3 either, then the narrow GNDVI
     range (0.44-0.55) is not a defect of the index: it is that in that
     window the plants really were still green.

PLANT IDENTIFICATION IN MISSION 4
---------------------------------
The original Mission 4 photos live in `raw_data/` and are not labeled by
plant. The field convention is **number of stones on the stick = plant
number**, visible in the lower-left corner of the frame. It was decoded
photo by photo:

    DJI_..._0002_D.JPG  1 stone    -> plant_01
    DJI_..._0003_D.JPG  2 stones   -> plant_02
    ...
    DJI_..._0009_D.JPG  8 stones   -> plant_08

i.e. sequential. The mapping is hard-coded in MISSION_4 and verified
visually; if anyone reprocesses that folder, check the crops before
trusting the order.

WHY ExG IS NOT USED TO SEGMENT HERE
-----------------------------------
ExG = (2G-R-B)/(R+G+B) measures EXCESS GREEN. A tan dry leaf has low or
negative ExG, so ExG would leave it OUT of the mask -- exactly the pixel
this analysis wants to measure. Using ExG here would bias the result
towards "nothing happens": the plant would lose mask area instead of
changing color, and the percentage of green inside the mask would stay
high by construction.

Instead, a FOLIAGE mask by hue (HSV) is used that accepts green AND
senescent, and excludes the rest of the scene by its own colors:

    blue tarp     H 100-135          -> out (outside the foliage range)
    floor/pot     S < 40 (grayish)   -> out
    soil          V < 55 (very dark) -> out
    foliage       H 5-95, S>=40, V>=55 -> IN (green, yellow and light brown)

The stick and the stones of the marker fall in the hue range of dry
foliage, which is why the lower strip of the frame (where they always are)
is discarded and a minimum area per connected region is applied.

METRICS
-------
Inside the foliage mask, each pixel is classified by hue:
    green       H 35-95   chlorophyll present
    yellow      H 22-35   chlorosis / early senescence
    brown       H  5-22   necrosis / dry leaf

    pct_green          % of the foliage that is still green   <- the main metric
    pct_senescent      % yellow + brown
    foliage_area_pct   % of the frame occupied by foliage (captures leaf drop)
    mean_gli           Green Leaf Index on the foliage, continuous
    mean_hue           mean hue of the foliage

ILLUMINATION CAVEAT, declared
-----------------------------
The 4 missions have very different illumination (documented in CLAUDE.md).
HUE (H) is the HSV component most robust to that -- a change in brightness
moves V, not H -- which is why the main metrics are proportions by hue and
not absolute brightness values. `mean_gli` is sensitive to illumination
and is reported as support, not as main evidence.
"""

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
import paths

PLANTS = [f"plant_{i:02d}" for i in range(1, 9)]
MS_VISITS = ["2026-07-06", "2026-07-14", "2026-07-20"]

DOSE = {"plant_01": 0.0, "plant_02": 0.5, "plant_03": 1.0, "plant_04": 1.5,
        "plant_05": 3.0, "plant_06": 0.0, "plant_07": 1.5, "plant_08": 3.0}
VARIETY = {p: ("Nacional" if int(p[-2:]) <= 5 else "CCN51") for p in PLANTS}

# Mission 4: raw folder + decoded mapping of the stone marker.
M4_DIR = paths.RAW_DATA / "Mission4_040822026" / "DJI_202608041126_001"
MISSION_4 = {
    "plant_01": "DJI_20260804113231_0002_D.JPG",   # 1 stone
    "plant_02": "DJI_20260804113614_0003_D.JPG",   # 2 stones
    "plant_03": "DJI_20260804113906_0004_D.JPG",   # 3 stones
    "plant_04": "DJI_20260804114137_0005_D.JPG",   # 4 stones
    "plant_05": "DJI_20260804114346_0006_D.JPG",   # 5 stones
    "plant_06": "DJI_20260804114433_0007_D.JPG",   # 6 stones
    "plant_07": "DJI_20260804114610_0008_D.JPG",   # 7 stones
    "plant_08": "DJI_20260804114739_0009_D.JPG",   # 8 stones
}
DATE_M4 = "2026-08-04"

# --- hue thresholds (OpenCV: H 0-179, S 0-255, V 0-255) ---
H_FOLIAGE = (5, 95)      # from light brown to green; excludes the tarp (100-135)
S_MIN, V_MIN = 40, 55    # discards gray (floor, pot) and dark (soil, shadow)
H_GREEN = (35, 95)
H_YELLOW = (22, 35)
H_BROWN = (5, 22)

BOTTOM_CROP = 0.12       # lower strip where the stone marker lives
AREA_MIN = 3000


# --------------------------------------------------------------------------
# INPUT
# --------------------------------------------------------------------------

def rgb_path(plant, mission):
    """RGB photo of a capture. Mission 4 comes from raw_data/, not from data/."""
    if mission == 4:
        return M4_DIR / MISSION_4[plant]
    folder = paths.DATA / plant / f"visit_{MS_VISITS[mission - 1]}"
    jpgs = sorted(folder.glob("*_D.JPG"))
    if not jpgs:
        raise FileNotFoundError(f"no RGB in {folder}")
    return jpgs[0]


def load_rgb(plant, mission, scale=0.5):
    """RGB of the capture, reduced by half (the analysis is about color, not edges)."""
    img = cv2.imread(str(rgb_path(plant, mission)))
    if img is None:
        raise FileNotFoundError(rgb_path(plant, mission))
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------
# FOLIAGE SEGMENTATION (green + senescent)
# --------------------------------------------------------------------------

def tarp_mask(rgb):
    """
    The blue tarp. It serves TWO purposes, both necessary:

    1. Delimit the analysis area. The concrete floor has a warm hue
       (H ~10-25) and enough saturation to leak into the foliage mask --
       validated visually: patches appeared on the concrete in the
       corners, which were counted as DRY leaf and inflated the senescent
       percentage, especially in Mission 1. The plant is always on the
       tarp, so restricting the analysis to the inside of the tarp removes
       that contamination by construction.

    2. Serve as a SCALE REFERENCE. The camera is mounted by hand on the
       ladder and the distance changes between missions (verified: in M1
       the tarp takes up much more of the frame than in M2/M3). That is why
       the foliage area in % of the frame is NOT comparable between dates.
       The tarp is a physical object of constant size, so the
       foliage/tarp ratio is.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S = hsv[..., 0], hsv[..., 1]
    m = ((H >= 100) & (H <= 135) & (S > 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def foliage_mask(rgb, tarp=None):
    """
    Foliage by hue, accepting green leaf AND dry leaf.

    It deliberately does NOT use ExG: see the module docstring. A tan leaf
    has negative ExG and would disappear from the mask, which is exactly
    the pixel that must be counted here.

    Only the inside of the tarp rectangle is analyzed (see tarp_mask):
    without that crop the concrete gets in as dry leaf.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    m = ((H >= H_FOLIAGE[0]) & (H <= H_FOLIAGE[1]) & (S >= S_MIN) & (V >= V_MIN))

    tarp = tarp_mask(rgb) if tarp is None else tarp
    if tarp.any():
        ys, xs = np.where(tarp)
        box = np.zeros_like(m)
        box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
        m &= box

    # the stone/stick marker is brown and would fall inside: the lower strip
    # of the frame, where it is always placed, is discarded.
    cut = int(m.shape[0] * (1 - BOTTOM_CROP))
    m[cut:, :] = False

    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                         np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    output = np.zeros_like(m, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= AREA_MIN:
            output |= (labels == i)
    return output


# --------------------------------------------------------------------------
# COLOR METRICS
# --------------------------------------------------------------------------

def color_metrics(rgb, mask, tarp=None):
    """Hue composition of the foliage + continuous support indices."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0][mask].astype(np.float64)
    n = max(H.size, 1)
    tarp_area = float(tarp.sum()) if tarp is not None else np.nan

    R = rgb[..., 0][mask].astype(np.float64)
    G = rgb[..., 1][mask].astype(np.float64)
    B = rgb[..., 2][mask].astype(np.float64)
    eps = 1e-9
    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    exg = (2 * G - R - B) / (R + G + B + eps)

    green = ((H >= H_GREEN[0]) & (H <= H_GREEN[1])).sum()
    yellow = ((H >= H_YELLOW[0]) & (H < H_YELLOW[1])).sum()
    brown = ((H >= H_BROWN[0]) & (H < H_BROWN[1])).sum()

    return {
        "n_px_foliage": int(H.size),
        "foliage_area_pct": 100 * mask.mean(),
        # normalized by the tarp: the only one comparable BETWEEN missions,
        # because the camera distance changes and the % of the frame does not
        # absorb it.
        "foliage_over_tarp_pct": 100 * H.size / tarp_area if tarp_area else np.nan,
        "tarp_area_pct": 100 * tarp_area / mask.size if tarp_area else np.nan,
        "pct_green": 100 * green / n,
        "pct_yellow": 100 * yellow / n,
        "pct_brown": 100 * brown / n,
        "pct_senescent": 100 * (yellow + brown) / n,
        "mean_hue": float(H.mean()) if H.size else np.nan,
        "mean_gli": float(gli.mean()) if H.size else np.nan,
        "mean_exg": float(exg.mean()) if H.size else np.nan,
    }


def process_all():
    rows = []
    for plant in PLANTS:
        for mission in (1, 2, 3, 4):
            try:
                rgb = load_rgb(plant, mission)
            except FileNotFoundError as e:
                print(f"  {plant} M{mission}: NO PHOTO ({e})")
                continue
            tarp = tarp_mask(rgb)
            m = foliage_mask(rgb, tarp)
            row = {"plant": plant, "mission": mission,
                   "date": DATE_M4 if mission == 4 else MS_VISITS[mission - 1],
                   "variety": VARIETY[plant], "dose_ug_L": DOSE[plant]}
            row.update(color_metrics(rgb, m, tarp))
            rows.append(row)
            print(f"  {plant} M{mission}  green={row['pct_green']:5.1f}%  "
                  f"senescent={row['pct_senescent']:5.1f}%  "
                  f"foliage/tarp={row['foliage_over_tarp_pct']:5.1f}%", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# FIGURES
# --------------------------------------------------------------------------

def fig_mask_validation(plant="plant_01", output=None):
    """
    MANDATORY visual check before believing the numbers: the foliage mask
    on the 4 missions, to confirm that it takes dry leaf and that it does
    not take tarp, pot or the marker stick.
    """
    fig, ax = plt.subplots(2, 4, figsize=(19, 7.4))
    for c, mission in enumerate((1, 2, 3, 4)):
        try:
            rgb = load_rgb(plant, mission)
        except FileNotFoundError:
            continue
        tarp = tarp_mask(rgb)
        m = foliage_mask(rgb, tarp)
        met = color_metrics(rgb, m, tarp)
        s = (slice(None, None, 2), slice(None, None, 2))

        ax[0, c].imshow(rgb[s]); ax[0, c].set_xticks([]); ax[0, c].set_yticks([])
        ax[0, c].set_title(f"M{mission} — real color", fontsize=10, loc="left")

        ov = np.zeros((*m[s].shape, 4))
        ov[m[s]] = [1.0, 0.0, 0.65, 0.40]
        ax[1, c].imshow(rgb[s]); ax[1, c].imshow(ov)
        ax[1, c].set_xticks([]); ax[1, c].set_yticks([])
        ax[1, c].set_title(f"foliage mask — {met['foliage_area_pct']:.1f}% of the frame\n"
                           f"green {met['pct_green']:.0f}% · "
                           f"senescent {met['pct_senescent']:.0f}%",
                           fontsize=9.5, loc="left")

    fig.suptitle(f"{plant} — validation of the foliage mask (green AND dry)\n"
                 "the mask must cover brown leaf; it must NOT touch tarp, pot or the stone marker",
                 fontsize=12.5, y=0.995, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2)
    output = output or paths.segmentation("figures", "rgb_color") / f"fig_validation_{plant}.png"
    fig.savefig(output, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


def fig_trajectory(df, output=None):
    """% of green foliage per plant, the 4 missions. The main figure."""
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.6))
    cmap = plt.cm.viridis
    for p in PLANTS:
        s = df[df.plant == p].sort_values("mission")
        if s.empty:
            continue
        col = cmap(DOSE[p] / 3.0)
        style = "-" if VARIETY[p] == "Nacional" else "--"
        marker = "o" if DOSE[p] > 0 else "s"
        axis = ax[0] if VARIETY[p] == "Nacional" else ax[1]
        axis.plot(s.mission, s.pct_green, style, marker=marker, color=col,
                  lw=2, ms=7, label=f"{p.replace('plant_','P')} · {DOSE[p]} mg/L"
                                    + (" (control)" if DOSE[p] == 0 else ""))
    for i, (axis, title) in enumerate(zip(ax, ["Nacional (P01–P05)", "CCN51 (P06–P08)"])):
        axis.axvspan(3, 4, color="0.85", alpha=.55, zorder=0)
        axis.text(3.5, 24, "window without\nMS data",
                  fontsize=8.5, color="0.35", va="bottom", ha="center")
        axis.set_ylim(20, 102)
        axis.set_xticks([1, 2, 3, 4])
        axis.set_xticklabels(["M1\n07-06", "M2\n07-14", "M3\n07-20", "M4\n08-04"])
        axis.set_ylabel("% of the foliage that is still green" if i == 0 else "")
        axis.set_title(title, fontsize=11)
        axis.grid(alpha=.3)
        axis.legend(fontsize=8.5, loc="lower left")
    fig.suptitle("Foliage discoloration, RGB only — the 4 missions\n"
                 "the index study covers M1–M3; the gray band is the window that was never measured",
                 fontsize=12.5, y=1.0, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    output = output or paths.segmentation("figures", "rgb_color") / "fig_green_trajectory.png"
    fig.savefig(output, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


def fig_foliage_area(df, output=None):
    """
    Foliage area normalized by the tarp -- what GNDVI CANNOT see.

    GNDVI is an INTENSIVE measure: it averages the color of the leaf pixels
    that survive, and does not know how many there are. If a plant loses
    half of its leaves but the remaining ones stay green, GNDVI does not
    move. This figure measures the other thing: HOW MUCH leaf there is.

    The normalization by the tarp is mandatory (the camera is mounted by
    hand); it was verified that the tarp takes up 62-65 % of the frame in
    the 4 missions, i.e. the distance was consistent and the ratio is
    interpretable.
    """
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=True)
    for p in PLANTS:
        s = df[df.plant == p].sort_values("mission")
        axis = ax[0] if VARIETY[p] == "Nacional" else ax[1]
        axis.plot(s.mission, s.foliage_over_tarp_pct,
                  "-" if VARIETY[p] == "Nacional" else "--",
                  marker="o" if DOSE[p] > 0 else "s",
                  color=plt.cm.viridis(DOSE[p] / 3.0), lw=2, ms=7,
                  label=f"{p.replace('plant_','P')} · {DOSE[p]} mg/L"
                        + (" (control)" if DOSE[p] == 0 else ""))
    for i, (axis, title) in enumerate(zip(ax, ["Nacional (P01–P05)", "CCN51 (P06–P08)"])):
        axis.axvspan(3, 4, color="0.85", alpha=.55, zorder=0)
        axis.set_xticks([1, 2, 3, 4])
        axis.set_xticklabels(["M1\n07-06", "M2\n07-14", "M3\n07-20", "M4\n08-04"])
        axis.set_ylabel("foliage area / tarp area  (%)" if i == 0 else "")
        axis.set_title(title, fontsize=11); axis.grid(alpha=.3)
        axis.legend(fontsize=8.5)
    fig.suptitle("Foliage area normalized by the tarp — what GNDVI cannot see\n"
                 "the Nacional plants lose leaf from M1; the CCN51 grow. GNDVI measures the color "
                 "of the leaf that remains, not how much remains",
                 fontsize=12.5, y=1.0, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    output = output or paths.segmentation("figures", "rgb_color") / "fig_foliage_area.png"
    fig.savefig(output, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


def fig_rgb_vs_gndvi(df, output=None):
    """
    Direct contrast: RGB colorimetry against GNDVI, in M1-M3 (where both
    exist). It answers Victor's question: if the plant lost chlorophyll
    between M1 and M3, GNDVI should have seen it.
    """
    med = pd.read_csv(paths.table("master_indices", "exg"))
    med["mission"] = med.visit.map({v: i + 1 for i, v in enumerate(MS_VISITS)})
    d = df[df.mission <= 3].merge(med[["plant", "mission", "GNDVI_median"]],
                                  on=["plant", "mission"], how="inner")

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))

    for p in PLANTS:
        s = d[d.plant == p].sort_values("mission")
        ax[0].plot(s.mission, s.pct_green, "-o", ms=5, lw=1.6, alpha=.8,
                   color=plt.cm.viridis(DOSE[p] / 3.0))
        ax[1].plot(s.mission, s.GNDVI_median, "-o", ms=5, lw=1.6, alpha=.8,
                   color=plt.cm.viridis(DOSE[p] / 3.0))
    for axis, title, ylab in ((ax[0], "Visible color (RGB)", "% of green foliage"),
                              (ax[1], "GNDVI (multispectral)", "GNDVI median")):
        axis.set_xticks([1, 2, 3])
        axis.set_xticklabels(["M1", "M2", "M3"])
        axis.set_title(title, fontsize=11); axis.set_ylabel(ylab); axis.grid(alpha=.3)

    r = np.corrcoef(d.pct_green, d.GNDVI_median)[0, 1]
    ax[2].scatter(d.pct_green, d.GNDVI_median, s=55,
                  c=[plt.cm.viridis(DOSE[p] / 3.0) for p in d.plant],
                  edgecolor="0.25", zorder=3)
    ax[2].set_xlabel("% of green foliage (RGB)")
    ax[2].set_ylabel("GNDVI median")
    ax[2].set_title(f"Do they agree?  r = {r:+.3f}  (n = {len(d)} captures)", fontsize=11)
    ax[2].grid(alpha=.3)

    fig.suptitle("RGB colorimetry vs. GNDVI in the missions where both exist (M1–M3)\n"
                 "if visible color does not drop in this window either, the narrow GNDVI range "
                 "is not a failure of the index",
                 fontsize=12.5, y=1.0, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    output = output or paths.segmentation("figures", "rgb_color") / "fig_rgb_vs_gndvi.png"
    fig.savefig(output, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")
    return r, d


def fig_m4_contact_sheet(output=None):
    """The 8 plants of Mission 4 in one plate, labeled with dose."""
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.2))
    for i, plant in enumerate(PLANTS):
        axis = ax[i // 4, i % 4]
        try:
            rgb = load_rgb(plant, 4, scale=0.35)
        except FileNotFoundError:
            continue
        tarp = tarp_mask(rgb)
        m = foliage_mask(rgb, tarp)
        met = color_metrics(rgb, m, tarp)
        h, w = rgb.shape[:2]
        axis.imshow(rgb[int(h * .18):int(h * .82), int(w * .22):int(w * .78)])
        axis.set_xticks([]); axis.set_yticks([])
        label = "control" if DOSE[plant] == 0 else f"{DOSE[plant]} mg/L"
        axis.set_title(f"{plant.replace('plant_','P')} · {VARIETY[plant]} · {label}\n"
                       f"green {met['pct_green']:.0f}% · senescent {met['pct_senescent']:.0f}%",
                       fontsize=10, loc="left")
    fig.suptitle("Mission 4 (2026-08-04) — the 8 plants, identified by the stone marker\n"
                 "this date has NO multispectral bands: it never entered the index calculation",
                 fontsize=12.5, y=0.998, x=0.008, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output = output or paths.segmentation("figures", "rgb_color") / "fig_contact_sheet_mission4.png"
    fig.savefig(output, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  {output.name}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 72)
    print("RGB colorimetric comparison, 4 missions (includes Mission 4)")
    print("=" * 72)

    df = process_all()
    path = paths.segmentation("tables", "rgb_color") / "rgb_color_missions.csv"
    df.to_csv(path, index=False)
    print(f"\n{path}  ({len(df)} rows)")

    print("\n--- % of green foliage, average per mission ---")
    print(df.groupby("mission")[["pct_green", "pct_senescent",
                                 "foliage_area_pct"]].mean().round(1).to_string())

    print("\n--- drop of green per plant (M1 -> M3 -> M4) ---")
    piv = df.pivot(index="plant", columns="mission", values="pct_green")
    piv["dose"] = [DOSE[p] for p in piv.index]
    piv["variety"] = [VARIETY[p] for p in piv.index]
    piv["M1_to_M3"] = piv[3] - piv[1]
    piv["M3_to_M4"] = piv[4] - piv[3]
    print(piv.round(1).to_string())

    print("\n--- correlation with the dose (Nacional, n=5) ---")
    nac = piv[piv.variety == "Nacional"]
    for col in ("M1_to_M3", "M3_to_M4"):
        r = np.corrcoef(nac.dose, nac[col])[0, 1]
        print(f"  {col}: r = {r:+.3f}")

    print("\nFigures...")
    for plant in ("plant_01", "plant_05"):
        fig_mask_validation(plant)
    fig_m4_contact_sheet()
    fig_trajectory(df)
    fig_foliage_area(df)
    r, d = fig_rgb_vs_gndvi(df)
    print(f"\ncorrelation RGB(%green) vs GNDVI in M1-M3: r = {r:+.3f}")
