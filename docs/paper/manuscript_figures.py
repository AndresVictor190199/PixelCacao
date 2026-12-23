"""
manuscript_figures.py
=====================
LIBRARY of build_manuscript.py: every figure of the manuscript that is made
from photographs, masks or result tables, plus the photo crops that the TikZ
diagrams use. The diagrams themselves are manuscript/figures/tikz/*.tex.

Photographs are only cropped, resized, outlined or tinted. CLASS MAPS are the
saved mask files (or the output of a classifier) painted on the real photograph
with the function and the colours of the labelling tool (color_utils.tint), so
they look as the annotator saw them. Where a figure shows a SIMULATED colour drift, it applies the model of script 25 (gains in linear
light, 8-bit re-encoding) with gains read from drift_perturbations.csv, and
the caption says so.

HELD-OUT PHOTOGRAPHS: the reference points are labelled blind. Until the three
annotators and the intra-rater repeat have finished (see withheld()), no figure
may show a class map of the six held-out photographs: check_not_withheld()
stops the build.
"""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIGS = HERE / "manuscript" / "figures"
ASSETS = FIGS / "assets"


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S25 = _import(ROOT / "pipeline" / "25_drift_sensitivity_mdc.py", "s25")
S26 = _import(ROOT / "pipeline" / "26_classifier_comparison.py", "s26")
S24, paths = S25.S24, S25.paths
GRID = paths.CLASSIFIER_GRID

LOW = ("hsv_hue_rule", "gaussian_mixture", "rbf_svm", "hgb_v2")          # first group
HIGH = ("ycbcr_centroid", "cielab_centroid", "m1_centroid")              # centroid group
NAME = {"hsv_hue_rule": "Hue rule", "cielab_centroid": "CIELAB centroid", "ycbcr_centroid": "CbCr centroid",
        "gaussian_mixture": "Gaussian mixture", "rbf_svm": "RBF SVM", "hgb_v2": "HGB",
        "m1_centroid": "M1-referenced centroid"}
SESSIONS = ("M1", "M2", "M3", "M4")
FIG1_TRAYS = ("plant_01", "plant_06")                                    # the two Cd-free controls
CLASS_RGB = S24.CU.C.CLASS_RGB                                           # colours of the labelling tool
TINT = 0.6                                                               # weight of the class colour over the photo
JPG = dict(dpi=300, facecolor="white", pil_kwargs=dict(quality=90))


def tray(plant):
    return f"tray {int(plant[-2:])}"


# ==========================================================================
# HELPERS
# ==========================================================================
def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "mathtext.fontset": "cm"})
    return plt


def letter(ax, s, title=""):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=10)
    if title:
        ax.set_title(title, loc="center", fontsize=9.5)


def bare(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def records():
    return {(r["plant"], r["session"]): r for r in S24.photos()}


def withheld():
    """(plant, session) of the held-out photos while their blind labels are not finished.

    Unlock only after verifying the three complete returns and the delayed repeat.
    """
    lines = [l.split() for l in (GRID / "heldout_images.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    held = {(p, S24.SESSIONS[v]) for p, v in lines}
    if len(list(paths.RATING_RETURNS.glob("answers_*.zip"))) < 4:
        return held
    validation = _import(paths.BASE / "29_point_validation.py", "s29")
    return set() if validation.collect(paths.RATING_RETURNS) is not None else held


def check_not_withheld(plant, session):
    if (plant, session) in withheld():
        raise SystemExit(f"[!] {plant} {session} is held out: its classes cannot be shown before the blind labels end")


def refined(mask, col):
    """3-class mask with the chroma refinement of the training labels."""
    lab, b = mask.copy(), col["box"]
    lab[b[0]:b[1], b[2]:b[3]] = S24.AV.refine_targets(mask[b[0]:b[1], b[2]:b[3]], col)
    return lab


def class_map(img, lab, alpha=TINT):
    """Class colours over the real photo, as the labelling tool paints them."""
    return S24.CU.tint(img, lab, alpha)


def drift(img, gains):
    """The drift model of script 25 on a whole crop."""
    return S24.linear_to_srgb_u8(S24.srgb_to_linear(img) * np.asarray(gains, np.float32))


def gains_of(t, **key):
    p = t["drift_perturbations"]
    for k, v in key.items():
        p = p[np.isclose(p[k], v)] if isinstance(v, float) else p[p[k] == v]
    if len(p) != 1:
        raise SystemExit(f"[!] {len(p)} drifts match {key}")
    return p.iloc[0], p.iloc[0][["gain_R", "gain_G", "gain_B"]].to_numpy(float)


def window(box, shape, aspect=4 / 3, pad=1.0):
    """Crop window of a given aspect around (y0, y1, x0, x1), inside the photo."""
    y0, y1, x0, x1 = box
    H, W = shape[:2]
    w = min(W, pad * max(x1 - x0, (y1 - y0) * aspect), H * aspect)
    h = w / aspect
    cx, cy = np.clip((x0 + x1) / 2, w / 2, W - w / 2), np.clip((y0 + y1) / 2, h / 2, H - h / 2)
    return tuple(int(round(q)) for q in (cy - h / 2, cy + h / 2, cx - w / 2, cx + w / 2))


def small(img, width, nearest=False):
    h = int(round(img.shape[0] * width / img.shape[1]))
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def outline(img, mask, color, width, close=0):
    """Contour of a mask drawn on a copy (mask and photo of the same size)."""
    m = mask.astype(np.uint8)
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    cont, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = img.copy()
    cv2.drawContours(out, [c for c in cont if cv2.contourArea(c) > 400], -1, color, width, cv2.LINE_AA)
    return out


def write_asset(name, rgb):
    ASSETS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ASSETS / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def save(plt, fig, name):
    fig.savefig(FIGS / name, **(JPG if name.endswith(".jpg") else {"dpi": 400}))
    plt.close(fig)


# ==========================================================================
# PHOTO CROPS FOR THE TIKZ DIAGRAMS
# ==========================================================================
EX_TRAY, EX_A, EX_B = "plant_02", "M2", "M3"          # example of the problem diagram
DRIFT_TRAY, DRIFT_A, DRIFT_B = "plant_06", "M1", "M4"  # example of a large measured drift


def assets(recs, t, clf):
    caps = t["capture_colour_drift"].set_index(["plant", "session"])
    swatch = {}
    for k, s in (("A", EX_A), ("B", EX_B)):
        img, mask, col = S24.load_capture(recs[(EX_TRAY, s)])
        write_asset(f"problem_{k}.jpg", small(img, 900))
        c = caps.loc[(EX_TRAY, s)]
        lab = np.float32([[[c.neutral_L, c.neutral_a, c.neutral_b]]])
        rgb = np.round(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[0, 0] * 255).astype(int)
        swatch[k] = ",".join(str(int(v)) for v in rgb)
    img, _, _ = S24.load_capture(recs[(EX_TRAY, EX_A)])
    _, g = gains_of(t, kind="measured_pair", plant=EX_TRAY, pair_or_session=f"{EX_A}->{EX_B}")
    write_asset("problem_sim.jpg", small(drift(img, g), 900))
    write_asset("setup_photo.jpg", small(S24.load_capture(recs[("plant_02", "M1")])[0], 1500))

    check_not_withheld(DRIFT_TRAY, DRIFT_A)
    img, mask, col = S24.load_capture(recs[(DRIFT_TRAY, DRIFT_A)])
    ya, yb, xa, xb = window(col["box"], img.shape, aspect=1.25, pad=1.02)
    _, g = gains_of(t, kind="measured_pair", plant=DRIFT_TRAY, pair_or_session=f"{DRIFT_A}->{DRIFT_B}")
    crop = img[ya:yb, xa:xb]
    write_asset("drift_before.jpg", small(crop, 700))
    write_asset("drift_after.jpg", small(drift(crop, g), 700))
    for tag, gg in (("before", np.ones(3)), ("after", g)):
        lab = np.zeros(mask.shape, np.uint8)
        y0, y1, x0, x1 = col["box"]
        px = drift(col["crop"], gg)[col["pm"]]
        view = np.zeros(col["pm"].shape, np.uint8)
        view[col["pm"]] = clf.predict("cielab_centroid", px)
        lab[y0:y1, x0:x1] = view
        write_asset(f"drift_classes_{tag}.jpg", small(class_map(drift(crop, gg), lab[ya:yb, xa:xb]), 700))
    return swatch


# ==========================================================================
# METHODS
# ==========================================================================
def fig_sessions(plt, recs):
    """One tray per variety in the four sessions, with the neutral region outlined. No classes."""
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 2.72))
    fig.subplots_adjust(left=0.032, right=0.998, top=0.925, bottom=0.004, wspace=0.03, hspace=0.03)
    for i, p in enumerate(FIG1_TRAYS):
        for j, s in enumerate(SESSIONS):
            img, mask, _ = S24.load_capture(recs[(p, s)])
            neutral, _ = S25.reference_masks(img, mask > 0)
            tile = small(img, 800)
            nm = cv2.resize(neutral.astype(np.uint8), tile.shape[1::-1], interpolation=cv2.INTER_AREA)
            halo = outline(tile, nm, (20, 20, 20), 9, close=9)
            axes[i, j].imshow(outline(halo, nm, (255, 255, 255), 4, close=9))
            bare(axes[i, j])
            if i == 0:
                axes[i, j].set_title(s, fontsize=10)
        axes[i, 0].set_ylabel(tray(p).capitalize(), fontsize=9)
    save(plt, fig, "fig_sessions.jpg")


SITE = HERE / "site_photos"
SITE_PANELS = (("station_under_shed.jpg", (0, 80, 1200, 1492), "Station under the shed"),
               ("nacional_tray_bags.jpg", None, "Nacional seedlings in bags"),
               ("ccn51_tray_label.jpg", None, "CCN 51 tray and its label"))


def fig_site(plt):
    """Phone photographs of the site: the station under the shed and the bagged seedlings in their trays."""
    from PIL import Image
    tiles = []
    for name, box, _ in SITE_PANELS:
        im = Image.open(SITE / name).convert("RGB")
        tiles.append(np.asarray(im.crop(box) if box else im))
    ratios = [t.shape[1] / t.shape[0] for t in tiles]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 6.9 / sum(ratios) * 1.0 + 0.3),
                             gridspec_kw=dict(width_ratios=ratios))
    fig.subplots_adjust(left=0.003, right=0.997, top=0.9, bottom=0.005, wspace=0.025)
    for ax, tile, (_, _, title), s in zip(axes, tiles, SITE_PANELS, "abc"):
        ax.imshow(tile)
        bare(ax)
        letter(ax, s, title)
    save(plt, fig, "fig_site.jpg")


LABEL_TRAYS = ("plant_01", "plant_02", "plant_03", "plant_04")


def fig_label_masks(plt, recs):
    """The saved 3-class label masks of trays 1-4, unmodified, over the photographs."""
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(4, 4, figsize=(6.9, 5.62))
    fig.subplots_adjust(left=0.032, right=0.998, top=0.962, bottom=0.044, wspace=0.03, hspace=0.03)
    for i, p in enumerate(LABEL_TRAYS):
        data = [S24.load_capture(recs[(p, s)]) for s in SESSIONS]
        b = np.array([d[2]["box"] for d in data])               # one window per tray, the same in the four sessions
        ya, yb, xa, xb = window((b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()), data[0][1].shape)
        for j, s in enumerate(SESSIONS):
            check_not_withheld(p, s)
            img, mask, _ = data[j]
            rel = Path("dataset") / "annotators" / paths.CLASSIFIER_ANNOTATOR / "masks"
            own = list((paths.CLASSIFIER_CORRECTIONS / p / rel).glob(f"{recs[(p, s)]['path'].stem}*"))
            if own and not np.array_equal(mask, cv2.imread(str(own[0]), cv2.IMREAD_UNCHANGED)):
                raise SystemExit(f"[!] {p} {s}: the mask in use is not the file saved by the annotator")
            ax = axes[i, j]
            ax.imshow(small(class_map(img[ya:yb, xa:xb], mask[ya:yb, xa:xb]), 900))
            bare(ax)
            if not own:
                ax.text(0.03, 0.05, "automatic", transform=ax.transAxes, fontsize=7.5, va="bottom",
                        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.9))
            if i == 0:
                ax.set_title(s, fontsize=10)
        axes[i, 0].set_ylabel(tray(p).capitalize(), fontsize=9)
    fig.legend(handles=[Patch(fc=np.array(CLASS_RGB[c]) / 255, ec="#666666", lw=0.5, label=n) for c, n in
                        ((S24.GREEN, "Healthy"), (S24.YELLOW, "Chlorotic"), (S24.BROWN, "Necrotic"))],
               loc="lower center", ncol=3, frameon=False, fontsize=8.5, borderaxespad=0.1)
    save(plt, fig, "fig_label_masks.jpg")


LABEL_EXAMPLE = ("plant_02", "M4")


def fig_mask_labels(plt, recs):
    """One training label: the photograph, the classes as labelled and the classes after the chroma rule."""
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.98))
    fig.subplots_adjust(left=0.004, right=0.996, top=0.89, bottom=0.01, wspace=0.03)
    img, mask, col = S24.load_capture(recs[LABEL_EXAMPLE])               # labelled by the annotator
    final = refined(mask, col)
    ya, yb, xa, xb = densest((mask != final).astype(np.float32), 900, 1200)
    for ax, lab, l, s in zip(axes, (None, mask, final), "abc",
                             ("Photograph", "Classes as labeled", "After the chroma rule")):
        view = img[ya:yb, xa:xb]
        ax.imshow(view if lab is None else class_map(view, lab[ya:yb, xa:xb]))
        letter(ax, l, s)
        bare(ax)
    save(plt, fig, "fig_mask_labels.jpg")


LEAFMASK_EXAMPLE = ("plant_03", "M3")      # automatic mask: its contour is SAM's own output, and it is not held out


def leafmask_assets(recs):
    """Real intermediate images of the two-step leaf mask, for the TikZ diagram diag_leafmask."""
    import joblib
    L3 = S24.AV.h
    check_not_withheld(*LEAFMASK_EXAMPLE)
    img, mask, col = S24.load_capture(recs[LEAFMASK_EXAMPLE])
    H, W = mask.shape
    res = L3.analyze(img, joblib.load(paths.CLASSIFIER / "models" / L3.C.MODEL_FILENAME))
    coarse, final = res["labels"] > 0, mask > 0
    prob = cv2.resize(res["prob_small"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    ya, yb, xa, xb = densest((coarse != final).astype(np.float32), 900, 1200)
    crop = img[ya:yb, xa:xb]
    write_asset("leafmask_photo.jpg", small(crop, 600))
    heat = (np.clip(prob[ya:yb, xa:xb], 0, 1)[..., None] * np.float32([0, 170, 60])
            + (1 - np.clip(prob[ya:yb, xa:xb], 0, 1))[..., None] * np.float32([235, 235, 235]))
    write_asset("leafmask_prob.jpg", small(heat.astype(np.uint8), 600))
    write_asset("leafmask_coarse.jpg", small(outline(crop, coarse[ya:yb, xa:xb], (255, 255, 255), 5), 600))
    write_asset("leafmask_final.jpg", small(outline(crop, final[ya:yb, xa:xb], (255, 255, 255), 5), 600))
    # tiles of step 2 over the region around the coarse mask (same rule as leaf_autolabel_sam.refine)
    crop_px, stride, margin = 512, 384, 160
    ys, xs = np.nonzero(coarse)
    y0, y1 = max(0, ys.min() - margin), min(H, ys.max() + margin)
    x0, x1 = max(0, xs.min() - margin), min(W, xs.max() + margin)

    view = small(img, 900)
    f = 900 / W
    over = view.copy()

    def rect(y, x, h, w, colour, width):
        cv2.rectangle(over, (int(x * f), int(y * f)), (int((x + w) * f), int((y + h) * f)), colour, width, cv2.LINE_AA)
    rect(y0, x0, y1 - y0, x1 - x0, (255, 255, 255), 2)                   # region processed by step 2
    rect(y0, x0, crop_px, crop_px, (255, 255, 0), 2)                     # two neighbouring tiles: they overlap
    rect(y0, x0 + stride, crop_px, crop_px, (255, 255, 0), 2)
    rect(ya, xa, yb - ya, xb - xa, (244, 114, 48), 3)                    # detail shown in the diagram
    write_asset("leafmask_tiles.jpg", over)


def densest(score, h, w, step=50):
    """Window (h x w) that holds most of `score`, on a coarse grid."""
    I = cv2.integral(score)
    best = max((I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x], -y, -x)
               for y in range(0, score.shape[0] - h, step) for x in range(0, score.shape[1] - w, step))
    y, x = -best[1], -best[2]
    return y, y + h, x, x + w


PATCHES = (("Healthy", ("lit_green-04", "dark_green-09", "pale_green-16")),
           ("Chlorotic", ("vivid_chloro-12", "yellow_green-05", "yellow_green-16")),
           ("Necrotic", ("typical_brown-16", "dull_light-10", "dull_dark-06")),
           ("Uncertain", ("glare-11", "dull_dark-05", "dull_light-13")),
           ("Not leaf", ("near_bg-00", "near_bg-02", "beige_not_leaf-09")))


def fig_reference_points(plt, recs):
    """Points of one CALIBRATION photo (no strata shown), and example patches of the five answers."""
    img, _, _ = S24.load_capture(recs[("plant_04", "M2")])
    pts = pd.read_csv(GRID / "pointsets" / "calibration" / f"{recs[('plant_04', 'M2')]['path'].stem}.csv")
    cand = pd.read_csv(GRID / "atlas" / "candidates" / "candidates.csv").set_index("candidate_id")
    sel = pd.read_csv(GRID / "atlas_selection.csv").drop_duplicates("candidate_id").set_index("candidate_id")
    by_stem = {r["path"].stem: r["path"] for r in recs.values()}
    fig = plt.figure(figsize=(6.9, 2.62))
    gs = fig.add_gridspec(3, 9, left=0.004, right=0.996, top=0.9, bottom=0.01, wspace=0.05, hspace=0.05,
                          width_ratios=[1.02, 1.02, 1.02, 1.02, 1, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[:, :4])
    ax.imshow(small(img, 1600))
    f = 1600 / img.shape[1]
    ax.scatter(pts.x * f, pts.y * f, s=15, c="white", edgecolors="black", linewidths=0.8)
    letter(ax, "a", "Random points on one photograph")
    bare(ax)
    half, cache = 110, {}
    for j, (name, ids) in enumerate(PATCHES):
        for i, cid in enumerate(ids):
            if sel.loc[cid, "answer"] != name.lower().replace(" ", "_"):
                raise SystemExit(f"[!] {cid} is not '{name}' in atlas_selection.csv")
            r = cand.loc[cid]
            if r.stem not in cache:
                cache[r.stem] = S24.CU.read_image(str(by_stem[r.stem]))[0]
            P = np.pad(cache[r.stem], ((half, half), (half, half), (0, 0)), mode="edge")
            a = fig.add_subplot(gs[i, 4 + j])
            a.imshow(P[int(r.y):int(r.y) + 2 * half, int(r.x):int(r.x) + 2 * half])
            for c, lw in (("black", 2.0), ("white", 0.9)):
                a.add_patch(plt.Rectangle((half - 13, half - 13), 26, 26, fill=False, ec=c, lw=lw))
            bare(a)
            if i == 0:
                a.set_title(name, fontsize=8.5)
                if j == 0:
                    a.text(-0.02, 1.30, "b", fontweight="bold", fontsize=10, transform=a.transAxes, va="top")
    save(plt, fig, "fig_reference_points.jpg")


def fig_decision_regions(plt, clf, train):
    """Class given by every classifier in the a*-b* plane, at the median L* of the training pixels."""
    from matplotlib.colors import to_rgb
    lab = S24.lab_cie(train["rgb"])
    L0 = float(np.median(lab[:, 0]))
    a, b = np.meshgrid(np.linspace(-50, 32, 657), np.linspace(-8, 70, 625))
    grid = np.stack([np.full_like(a, L0), a, b], -1).astype(np.float32)
    rgb = cv2.cvtColor(grid, cv2.COLOR_Lab2RGB)
    back = cv2.cvtColor(np.clip(rgb, 0, 1), cv2.COLOR_RGB2Lab)
    ok = np.abs(back - grid).max(-1) < 1.0                              # colours that sRGB can show
    px = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8).reshape(-1, 3)
    hist = {c: cv2.GaussianBlur(np.histogram2d(lab[train["y"] == c][:, 2], lab[train["y"] == c][:, 1],
                                               bins=(156, 164), range=((-8, 70), (-50, 32)))[0], (0, 0), 2)
            for c in CLASS_RGB}
    ax_a, ax_b = np.arange(-49.75, 32, 0.5), np.arange(-7.75, 70, 0.5)

    def mass(h, q):                                                      # density level that encloses a share q
        v = np.sort(h.ravel())[::-1]
        return v[np.searchsorted(np.cumsum(v), q * v.sum())]

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    level = {c: mass(hist[c], 0.9) for c in CLASS_RGB}
    grid_h = cv2.remap(hist[S24.GREEN].astype(np.float32), ((a + 49.75) * 2).astype(np.float32),
                       ((b + 7.75) * 2).astype(np.float32), cv2.INTER_LINEAR)
    healthy = grid_h > level[S24.GREEN]                                  # where 90 % of the healthy pixels lie
    fig = plt.figure(figsize=(6.9, 4.35))
    gs = fig.add_gridspec(2, 6, left=0.06, right=0.995, top=0.885, bottom=0.10, wspace=0.10, hspace=0.46,
                          width_ratios=(1.75, 0.27, 1, 1, 1, 1))
    key = fig.add_subplot(gs[:, 0])
    rows = (("hsv_hue_rule", "gaussian_mixture", "rbf_svm", "hgb_v2"), ("ycbcr_centroid", "cielab_centroid", "m1_centroid"))
    panels = [(key, None, "a")] + [(fig.add_subplot(gs[i, 2 + j]), m, "bcdefgh"[4 * i + j])
                                   for i, r in enumerate(rows) for j, m in enumerate(r)]
    for ax, m, l in panels:
        ax.set_facecolor("#eeeeee")
        if m is None:
            for c, col in CLASS_RGB.items():
                ax.contourf(ax_a, ax_b, hist[c], levels=[level[c], hist[c].max()], colors=[to_rgb(np.array(col) / 255)], alpha=0.75)
                ax.contour(ax_a, ax_b, hist[c], levels=[level[c]], colors=["#444444"], linewidths=0.8)
        else:
            cls = clf.predict(m, px, "plant_01").reshape(a.shape)
            show = np.full(a.shape + (3,), 238, np.uint8)
            for c, col in CLASS_RGB.items():
                show[(cls == c) & ok] = np.round(np.array(col) * 0.5 + 255 * 0.5)
            ax.imshow(show, origin="lower", extent=(-50, 32, -8, 70), aspect="auto", interpolation="nearest")
            lost = (healthy & ok & (cls != S24.GREEN)).astype(float)      # healthy colours on the damaged side
            if lost.any():
                ax.contourf(a, b, lost, levels=[0.5, 1.5], colors="none", hatches=["/////"])
            limit = np.where(ok, (cls == S24.GREEN).astype(float), np.nan)
            ax.contour(a, b, limit, levels=[0.5], colors=["black"], linewidths=1.7)
            ax.contour(ax_a, ax_b, hist[S24.GREEN], levels=[level[S24.GREEN]], colors=["#0b3d1a"], linewidths=0.9, linestyles="dashed")
        name = "Labeled colors" if m is None else {"m1_centroid": "M1-referenced"}.get(m, NAME[m])
        ax.set_title(name, fontsize=8, loc="right" if m else "center", pad=4)
        ax.text(0.0, 1.03, l, fontweight="bold", fontsize=9, transform=ax.transAxes, va="bottom")
        ax.set_xlim(-50, 32), ax.set_ylim(-8, 70)
        ax.set_xticks([-40, -20, 0, 20])
        ax.set_yticks([0, 20, 40, 60])
        ax.tick_params(labelsize=7)
        if m and l not in "bf":
            ax.set_yticklabels([])
    for x, y, s in ((-25, 33, "healthy"), (-7, 50, "chlorotic"), (4, 22, "necrotic")):
        key.text(x, y, s, fontsize=8, ha="center", va="center")
    key.set_xlabel("$a^*$   (green to red)", fontsize=8)
    key.set_ylabel("$b^*$   (blue to yellow)", fontsize=8, labelpad=1)
    for ax, m, l in panels[1:]:
        if l in "fgh":
            ax.set_xlabel(r"$a^*$", fontsize=8, labelpad=1)
    for i, s in enumerate(("First group", "Centroid group")):
        q = panels[1 + 4 * i][0].get_position()
        fig.text(q.x0, q.y1 + 0.058, s, fontsize=8.8, fontweight="bold", color=S25.INK)
    q = gs[1, 5].get_position(fig)
    fig.legend(handles=[Line2D([], [], color="black", lw=1.7, label="limit between\nhealthy and\ndamaged"),
                        Line2D([], [], color="#0b3d1a", lw=0.9, ls="--", label="colors labeled\nhealthy (a)"),
                        Patch(fc="white", ec="black", lw=0.4, hatch="/////", label="labeled healthy,\nclassified as\ndamaged")],
               loc="center left", bbox_to_anchor=(q.x0 - 0.002, (q.y0 + q.y1) / 2), frameon=False, fontsize=7,
               handlelength=1.4, handletextpad=0.5, labelspacing=1.1, borderpad=0, borderaxespad=0)
    save(plt, fig, "fig_decision_regions.pdf")
    return L0


GRID_TRAY, GRID_SESSION, GRID_METHOD, GRID_DE = "plant_01", "M1", "cielab_centroid", 14
TO_DAMAGED, TO_HEALTHY = (226, 62, 0), (0, 98, 224)


def fig_drift_grid(plt, recs, t, clf):
    """The six controlled directions: the two ends against the original, and the pixels that change class."""
    from matplotlib.patches import Patch
    check_not_withheld(GRID_TRAY, GRID_SESSION)
    img, mask, col = S24.load_capture(recs[(GRID_TRAY, GRID_SESSION)])
    h, w = 900, 1860
    score = (mask != 0).astype(np.float32)
    ya, yb, xa, xb = densest(score, h, w)
    crop = img[ya:yb, xa:xb]
    na, nb = densest(score[ya:yb + 1, xa:xb] + 3 * (mask[ya:yb + 1, xa:xb] > S24.GREEN), h, w // 3)[2:]   # leaves of panel a
    c = t["capture_colour_drift"].set_index(["plant", "session"]).loc[(GRID_TRAY, GRID_SESSION)]
    floor = cv2.cvtColor(np.float32([[[c.neutral_L, c.neutral_a, c.neutral_b]]]), cv2.COLOR_Lab2RGB)
    floor = np.round(np.clip(floor, 0, 1) * 255).astype(np.uint8)
    L = t["drift_severity_long"]
    L = L[(L.plant == GRID_TRAY) & (L.session == GRID_SESSION) & (L.method == GRID_METHOD)].set_index("perturbation_id")

    y0, y1, x0, x1 = col["box"]
    full = np.zeros(mask.shape + (3,), np.uint8)
    full[y0:y1, x0:x1] = col["crop"]
    leaf = np.zeros(mask.shape, bool)
    leaf[y0:y1, x0:x1] = col["pm"]
    px, leaf = full[ya:yb, xa:xb][leaf[ya:yb, xa:xb]], leaf[ya:yb, xa:xb]

    def damaged(g):
        return clf.predict(GRID_METHOD, drift(px, g), GRID_TRAY) != S24.GREEN
    before = damaged(np.ones(3))
    grey = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    grey = (0.6 * grey + 0.4 * 255).astype(np.uint8)

    dirs = (("session_M2", "From M1\ntoward M2"), ("session_M3", "From M1\ntoward M3"),
            ("session_M4", "From M1\ntoward M4"), ("blue-yellow", "Bluer (−)\nto yellower (+)"),
            ("green-magenta", "Magenta (−)\nto greener (+)"), ("exposure", "Darker (−)\nto brighter (+)"))
    fig, axes = plt.subplots(6, 3, figsize=(6.9, 7.1))
    fig.subplots_adjust(left=0.135, right=0.998, top=0.95, bottom=0.032, wspace=0.025, hspace=0.04)
    strip = 150
    for i, (d, name) in enumerate(dirs):
        found = [gains_of(t, kind="controlled", direction=d, sign=k, delta_target=float(GRID_DE)) for k in (-1, 1)]
        bands = np.zeros((h + strip, w, 3), np.uint8)
        for k, g in enumerate((found[0][1], np.ones(3), found[1][1])):
            part = slice(k * (w // 3), (k + 1) * (w // 3))
            bands[:h, part] = drift(crop[:, na:nb], g)
            bands[h:, part] = drift(floor, g)
        for k in (1, 2):
            cv2.line(bands, (k * w // 3, 0), (k * w // 3, h + strip), (255, 255, 255), 9)
        cv2.line(bands, (0, h), (w, h), (255, 255, 255), 9)
        axes[i, 0].imshow(small(bands, 1100))
        axes[i, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8, labelpad=3)
        for ax, (p, g) in zip(axes[i, 1:], found):
            after = damaged(g)
            show, tone = grey.copy(), np.zeros((len(px), 3), np.uint8)
            tone[:] = show[leaf]
            tone[after & ~before], tone[before & ~after] = TO_DAMAGED, TO_HEALTHY
            show[leaf] = tone
            ax.imshow(small(np.vstack([show, np.full((strip, w, 3), 255, np.uint8)]), 1100))
            ax.text(0.5, 0.005, f"{L.kappa[p['id']]:+.1f} points".replace("-", "−").replace("+0.0", "0.0"), transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=8)
    for ax in axes.ravel():
        bare(ax)
    for k, word in enumerate((f"−{GRID_DE}", "Original", f"+{GRID_DE}")):
        axes[0, 0].text((k + 0.5) / 3, 1.03, word, transform=axes[0, 0].transAxes, ha="center", va="bottom", fontsize=8.5)
    for ax, x in zip(axes[0, 1:], ("−", "+")):
        ax.text(0.5, 1.03, f"Class changes at {x}{GRID_DE}", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
    for ax, l in zip(axes[0], "abc"):
        ax.text(0.0, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.legend(handles=[Patch(fc=np.array(q) / 255, label=n) for q, n in
                        ((TO_DAMAGED, "Healthy before, damaged after the drift"),
                         (TO_HEALTHY, "Damaged before, healthy after the drift"))],
               loc="lower center", ncol=2, frameon=False, fontsize=8.5, borderaxespad=0.1, bbox_to_anchor=(0.566, 0))
    save(plt, fig, "fig_drift_grid.jpg")


# ==========================================================================
# RESULTS
# ==========================================================================
def fig_floor_colour(plt, t):
    """Measured floor colour: channel ratios by session, and the colours themselves."""
    caps = t["capture_colour_drift"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1), constrained_layout=True, width_ratios=(1.15, 1))
    ax = axes[0]
    S25._style(ax)
    colour, marker = {"M1": "#666666"} | S25.SESSION_COLORS, {"M1": "^"} | S25.SESSION_MARKERS
    for s in SESSIONS:
        q = caps[caps.session == s]
        ax.scatter(q.neutral_R_over_G, q.neutral_B_over_G, s=38, marker=marker[s], color=colour[s], edgecolor="white",
                   linewidth=0.8, zorder=3, label=s)
        dx, dy, ha = {"M1": (0.026, -0.003, "left"), "M2": (0.018, 0, "left"), "M3": (0.018, 0.005, "left"),
                      "M4": (-0.018, -0.004, "right")}[s]
        ax.text(q.neutral_R_over_G.mean() + dx, q.neutral_B_over_G.mean() + dy, s, fontsize=9, ha=ha, va="center")
    ax.axhline(1, color=S25.INK2, lw=0.6, ls=(0, (4, 3))), ax.axvline(1, color=S25.INK2, lw=0.6, ls=(0, (4, 3)))
    ax.set_xlabel("Red / green of the floor (linear light)")
    ax.set_ylabel("Blue / green of the floor (linear light)")
    letter(ax, "a")
    ax = axes[1]
    for i, p in enumerate(sorted(caps.plant.unique())):
        for j, s in enumerate(SESSIONS):
            c = caps[(caps.plant == p) & (caps.session == s)].iloc[0]
            rgb = cv2.cvtColor(np.float32([[[c.neutral_L, c.neutral_a, c.neutral_b]]]), cv2.COLOR_Lab2RGB)[0, 0]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=np.clip(rgb, 0, 1), lw=0))
            ax.text(j + 0.5, i + 0.52, "ref." if s == "M1" else f"{c.neutral_dE_vs_M1:.1f}", ha="center", va="center",
                    fontsize=8, color="black")
    ax.set_xlim(0, 4), ax.set_ylim(8, 0)
    ax.set_xticks(np.arange(4) + 0.5, SESSIONS), ax.set_yticks(np.arange(8) + 0.5, [f"Tray {k}" for k in range(1, 9)])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    letter(ax, "b")
    save(plt, fig, "fig_floor_colour.pdf")


def fig_motivation(plt, t):
    caps = t["capture_colour_drift"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2), sharey=True, constrained_layout=True)
    for ax, col, lab, l in ((axes[0], "neutral_dE_vs_M1", "Color shift of concrete floor (ΔE*ab)", "a"),
                            (axes[1], "tarp_dE_vs_M1", "Color shift of blue tarpaulin (ΔE*ab)", "b")):
        S25._style(ax)
        for s in SESSIONS[1:]:
            q = caps[caps.session == s]
            ax.scatter(q[col], q.healthy_leaf_dE_vs_M1, s=34, marker=S25.SESSION_MARKERS[s],
                       color=S25.SESSION_COLORS[s], edgecolor="white", linewidth=0.8, label=f"{s} vs M1", zorder=3)
        ax.set_xlabel(lab)
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 18.5)
        letter(ax, l)
    axes[0].set_ylabel("Color shift of healthy leaf (ΔE*ab)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    save(plt, fig, "fig_motivation.pdf")


def fig_curves(plt, t):
    med = t["median_kappa"]
    panels = (("session_M2", "Toward M2"), ("session_M3", "Toward M3"), ("session_M4", "Toward M4"),
              ("blue-yellow", "Blue (−) to yellow (+)"), ("green-magenta", "Magenta (−) to green (+)"),
              ("exposure", "Darker (−) to brighter (+)"))
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 5.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, (d, title), l in zip(axes.ravel(), panels, "abcdef"):
        S25._style(ax)
        ax.axhline(0, color=S25.INK2, lw=0.7)
        ax.axvline(0, color=S25.INK2, lw=0.7)
        for m in HIGH + LOW:                                      # first group drawn on top
            c = med[(d, m)]
            x, y = np.r_[c.index.values, 0.0], np.r_[c.values, 0.0]
            k = np.argsort(x)
            ax.plot(x[k], y[k], color=S25.COLORS[m], lw=1.4, marker=S25.MARKERS[m], ms=3.6,
                    markeredgecolor="white", markeredgewidth=0.4, label=NAME[m])
        ax.set_xticks([-14, -7, 0, 7, 14])
        letter(ax, l, title)
        ax.title.set_fontsize(8.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in severity (points)")
    for ax in axes[1]:
        ax.set_xlabel("Nominal floor-reference shift (ΔE*ab)", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    o = [l.index(NAME[m]) for m in LOW + HIGH]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    save(plt, fig, "fig_curves.pdf")


def fig_canopy_classes(plt, recs, t, clf):
    """The seven class maps of ONE photo, as taken and under one measured drift."""
    check_not_withheld(DRIFT_TRAY, DRIFT_A)
    img, mask, col = S24.load_capture(recs[(DRIFT_TRAY, DRIFT_A)])
    p, g = gains_of(t, kind="measured_pair", plant=DRIFT_TRAY, pair_or_session=f"{DRIFT_A}->{DRIFT_B}")
    L = t["drift_severity_long"]
    L = L[(L.plant == DRIFT_TRAY) & (L.session == DRIFT_A) & (L.perturbation_id == p["id"])].set_index("method")
    y0, y1, x0, x1 = col["box"]
    ya, yb, xa, xb = window(col["box"], img.shape, aspect=1.3, pad=1.02)
    order = ("gaussian_mixture", "rbf_svm", "hgb_v2", "hsv_hue_rule", "ycbcr_centroid", "cielab_centroid", "m1_centroid")
    fig, axes = plt.subplots(4, 4, figsize=(6.9, 6.1))
    fig.subplots_adjust(left=0.035, right=0.998, top=0.965, bottom=0.06, wspace=0.03, hspace=0.17)
    k = 3                                                         # one pixel in nine is enough for the display
    for half, (gg, word) in enumerate(((np.ones(3), "as taken"), (g, "with the drift"))):
        crop = drift(col["crop"], gg)[::k, ::k]
        pm = col["pm"][::k, ::k]
        photo = img[y0:y1, x0:x1] if half == 0 else drift(img[y0:y1, x0:x1], gg)
        ax = axes[2 * half, 0]
        ax.imshow(drift(img[ya:yb, xa:xb], gg)[::k, ::k])
        ax.set_title(f"Photograph {word}", fontsize=8.6)
        for ax, m in zip(axes[2 * half:2 * half + 2].ravel()[1:], order):
            lab = np.zeros(mask.shape, np.uint8)[::k, ::k]
            view = np.zeros(pm.shape, np.uint8)
            view[pm] = clf.predict(m, crop[pm], DRIFT_TRAY)
            full = np.zeros(mask.shape, np.uint8)
            full[y0:y1, x0:x1] = np.repeat(np.repeat(view, k, 0), k, 1)[:y1 - y0, :x1 - x0]
            full[y0:y1, x0:x1][~col["pm"]] = 0
            ax.imshow(class_map(drift(img[ya:yb, xa:xb], gg), full[ya:yb, xa:xb])[::k, ::k])
            s0 = L.S[m] - L.kappa[m]
            txt = f"{s0:.1f} %" if half == 0 else f"{L.S[m]:.1f} % ({L.kappa[m]:+.1f})"
            ax.set_title(f"{ {'m1_centroid': 'M1-referenced'}.get(m, NAME[m])}: {txt}", fontsize=7.5)
        axes[2 * half, 0].text(-0.06, 1.06, "ab"[half], fontweight="bold", fontsize=10, transform=axes[2 * half, 0].transAxes)
    for ax in axes.ravel():
        bare(ax)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=np.array(CLASS_RGB[c]) / 255, edgecolor="#555555", label=name)
               for c, name in ((S24.GREEN, "Healthy"), (S24.YELLOW, "Chlorotic"), (S24.BROWN, "Necrotic"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    save(plt, fig, "fig_canopy_classes.jpg")


def fig_slope(plt, t):
    """How the drift sensitivity beta is obtained: |kappa| of the 70 chromatic controlled gains against their shift."""
    L, sens = t["drift_severity_long"], t["drift_sensitivity"].set_index("method")
    L = L[(L.kind == "controlled") & (L.family != "exposure")]
    x = np.array([0, 15.0])
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.15), sharex=True, constrained_layout=True,
                             gridspec_kw=dict(width_ratios=(1, 1, 1.05)))
    jitter = np.random.default_rng(0)                                     # display only
    for ax, m, l in zip(axes, ("hgb_v2", "cielab_centroid"), "ab"):
        S25._style(ax)
        d, b, col = L[L.method == m], sens.beta_chromatic[m], S25.COLORS[m]
        ax.scatter(d.reference_dE + jitter.uniform(-0.45, 0.45, len(d)), d.kappa.abs(), s=3, color=col, alpha=0.22,
                   lw=0, rasterized=True, label="One photograph, one gain")
        mean = d.kappa.abs().groupby(d.delta).mean()
        ax.plot(mean.index, mean.values, "o", ms=4.6, mfc="white", mec=S25.INK, mew=1.0, zorder=4, label="Mean at each shift")
        ax.plot(x, b * x, color=S25.INK, lw=1.4, zorder=3, label="Line through zero")
        ax.text(0.04, 0.97, f"slope β = {b:.2f}\n10 units of shift:\n{10 * b:.1f} points", transform=ax.transAxes, va="top",
                fontsize=8, color=S25.INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_ylim(0, 24.5)
        letter(ax, l, NAME[m])
    axes[0].set_ylabel("Absolute change in severity,\n" + r"$|\kappa|$ (percentage points)")
    h, n = axes[0].get_legend_handles_labels()
    ax = axes[2]
    S25._style(ax)
    for m in HIGH + LOW:
        b = sens.beta_chromatic[m]
        ax.plot(x, b * x, color=S25.COLORS[m], lw=1.6, ls="-" if m in LOW else (0, (5, 2)))
        ax.plot(14, b * 14, S25.MARKERS[m], color=S25.COLORS[m], ms=5, mec="white", mew=0.6, zorder=4)
    for g, name, x0, y0, ha in ((LOW, "First group", 14.8, 0.2, "right"), (HIGH, "Centroids", 0.6, 5.5, "left")):
        b = sens.beta_chromatic[list(g)]
        ax.text(x0, y0, f"{name}\nβ = {b.min():.2f}–{b.max():.2f}", fontsize=8, color=S25.INK, va="bottom", ha=ha)
    ax.set_ylim(0, 7)
    letter(ax, "c", "All seven classifiers")
    for ax in axes:
        ax.set_xlim(0, 15)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
        ax.set_xlabel("Shift of the floor color (ΔE*ab)", fontsize=8.3)
    from matplotlib.lines import Line2D
    for m in LOW + HIGH:
        h.append(Line2D([], [], color=S25.COLORS[m], lw=1.4, ls="-" if m in LOW else (0, (3, 1.5)), marker=S25.MARKERS[m], ms=5,
                        mec="white", mew=0.5))
        n.append({"m1_centroid": "M1-referenced"}.get(m, NAME[m]))
    leg = fig.legend(h, n, loc="outside lower center", ncol=4, frameon=False, fontsize=7.8, columnspacing=1.4)
    leg.legend_handles[0].set_alpha(0.8)
    leg.legend_handles[0].set_sizes([14])
    save(plt, fig, "fig_slope.pdf")


def fig_percentile(plt, t):
    """How Q95 is obtained: every floor-derived gain on every photograph, then the 95th percentile of |kappa|."""
    from matplotlib.colors import LinearSegmentedColormap
    L, mdc = t["drift_severity_long"], t["mdc95"].set_index("method").mdc95
    L = L[L.kind == "measured_pair"].assign(k=lambda d: d.kappa.abs())
    origin = t["drift_perturbations"].set_index("id").plant
    M = L[L.method == "hgb_v2"].pivot(index=["session", "plant"], columns="perturbation_id", values="k").sort_index()
    M = M[sorted(M.columns, key=lambda i: (origin[i], i))]
    if M.shape != (32, 96) or M.isna().any().any():
        raise ValueError(f"Expected 32 photographs x 96 gains, found {M.shape}")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.35), constrained_layout=True, gridspec_kw=dict(width_ratios=(1.12, 1)))
    ax = axes[0]
    im = ax.imshow(M.to_numpy(), aspect="auto", interpolation="nearest", rasterized=True,
                   cmap=LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#257de0", "#0b2545"]))
    for y in (8, 16, 24):
        ax.axhline(y - 0.5, color="white", lw=1.6)
    for x in range(12, 96, 12):
        ax.axvline(x - 0.5, color="white", lw=0.9)
    ax.set_yticks([3.5, 11.5, 19.5, 27.5], SESSIONS)
    ax.set_xticks(np.arange(8) * 12 + 5.5, [str(i) for i in range(1, 9)])
    ax.tick_params(length=0)
    ax.set_ylabel("32 photographs, by session")
    ax.set_xlabel("96 floor-derived gains, by tray of origin")
    bar = fig.colorbar(im, ax=ax, location="bottom", shrink=0.75, aspect=28, pad=0.02)
    bar.set_label(r"$|\kappa|$ (percentage points)", fontsize=8.3)
    bar.outline.set_linewidth(0.4)
    letter(ax, "a", "HGB: 32 × 96 = 3072 changes")
    ax.title.set_fontsize(9)

    ax = axes[1]
    S25._style(ax)
    ax.axhline(95, color=S25.INK, lw=0.9, ls=(0, (4, 2)))
    for g, text in ((LOW, "first\ngroup"), (HIGH, "centroids")):
        q = mdc[list(g)]
        ax.axvspan(q.min(), q.max(), ymax=95 / 104, color="#dcdcdc", alpha=0.6, lw=0, zorder=0)
        ax.text(q.mean() if g is HIGH else (q.min() + q.max()) / 2, 3, f"{q.min():.1f}–{q.max():.1f}\n{text}", ha="center",
                va="bottom", fontsize=7.6, color=S25.INK)
    for m in LOW + HIGH:
        k = np.sort(L[L.method == m].k.to_numpy())
        ax.plot(k, 100 * np.arange(1, len(k) + 1) / len(k), color=S25.COLORS[m], lw=1.4, ls="-" if m in LOW else (0, (5, 2)))
        ax.plot(mdc[m], 95, S25.MARKERS[m], color=S25.COLORS[m], ms=5.4, mec="white", mew=0.6, zorder=5,
                label={"m1_centroid": "M1-referenced"}.get(m, NAME[m]))
    ax.text(18.3, 93.2, "95 %", ha="right", va="top", fontsize=8, color=S25.INK)
    ax.set_xlim(0, 18.5)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18])
    ax.set_xlabel(r"$|\kappa|$ (percentage points)")
    ax.set_ylabel("Simulated changes up to this size (%)")
    ax.legend(frameon=False, fontsize=7.6, loc="lower right", bbox_to_anchor=(1.02, 0.17), handletextpad=0.2, labelspacing=0.35)
    letter(ax, "b", "Reading the percentile")
    ax.title.set_fontsize(9)
    save(plt, fig, "fig_percentile.pdf")


def fig_prior_distance(plt, t, train):
    """Four a*-b* rules of script 30, drawn from their saved parameters: distance x class prior."""
    d = t["decision_rule_definitions"]
    vec = lambda rule, par: np.array([float(x) for x in str(d[(d.rule == rule) & (d.parameter == par)]["value"].iloc[0]).split(",")])
    classes = ((S24.GREEN, "healthy"), (S24.YELLOW, "chlorotic"), (S24.BROWN, "necrotic"))
    mean = {c: vec("ab_centroid_flat", f"mean {n}") for c, n in classes}
    cov = {"centroid": np.eye(2) * vec("ab_centroid_flat", "pooled variance per axis")[0],
           "lda": vec("ab_lda_*", "pooled covariance (row-major)").reshape(2, 2)}
    prior = {"flat": {c: 0.0 for c, _ in classes}, "prior": {c: vec("(all prior)", f"log prior {n}")[0] for c, n in classes}}
    xr, yr = (-50, 32), (-8, 70)
    a, b = np.meshgrid(np.linspace(*xr, 657), np.linspace(*yr, 625))
    lab = S24.lab_cie(train["rgb"])
    hist = {c: cv2.GaussianBlur(np.histogram2d(lab[train["y"] == c][:, 2], lab[train["y"] == c][:, 1], bins=(156, 164),
                                               range=(yr, xr))[0], (0, 0), 2) for c, _ in classes}

    def score(c, model, p):
        v = np.stack([a, b], -1) - mean[c]
        return -0.5 * np.einsum("...i,ij,...j", v, np.linalg.inv(cov[model]), v) + prior[p][c]

    def level(h, q=0.8):
        v = np.sort(h.ravel())[::-1]
        return v[np.searchsorted(np.cumsum(v), q * v.sum())]

    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.75), sharex=True, sharey=True, constrained_layout=True)
    first = None
    angle = np.linspace(0, 2 * np.pi, 200)
    for ax, (model, p, title), l in zip(axes, (("centroid", "flat", "Euclidean,\nequal priors"), ("centroid", "prior", "Euclidean,\nclass prior"),
                                              ("lda", "flat", "Shared covariance,\nequal priors"), ("lda", "prior", "Shared covariance,\nclass prior")), "abcd"):
        s = np.stack([score(c, model, p) for c, _ in classes])
        win = s.argmax(0)
        show = np.zeros(a.shape + (3,), np.uint8)
        for i, (c, _) in enumerate(classes):
            show[win == i] = np.round(np.array(CLASS_RGB[c]) * 0.62 + 255 * 0.38)
        ax.imshow(show, origin="lower", extent=(*xr, *yr), aspect="auto", interpolation="nearest", rasterized=True)
        for c, _ in classes:
            ax.contour(np.arange(-49.75, 32, 0.5), np.arange(-7.75, 70, 0.5), hist[c], levels=[level(hist[c])], colors="black", linewidths=0.8)
            ax.plot(*mean[c], "o", ms=3.6, color="black")
        edge = s[0] - s[1:].max(0)                                        # zero on the healthy-damaged boundary
        if first is None:
            first = edge
        else:
            ax.contour(a, b, first, levels=[0], colors="#0b3fb5", linewidths=1.3, linestyles="--")
        ring = mean[S24.GREEN][:, None] + np.linalg.cholesky(cov[model]) @ np.stack([np.cos(angle), np.sin(angle)])
        ax.plot(*ring, color="white", lw=1.5)
        ax.set_title(l, loc="left", fontweight="bold", fontsize=10)
        ax.set_title(title, fontsize=8.4)
        ax.set_xlim(*xr), ax.set_ylim(*yr)
        ax.set_xticks([-40, -20, 0, 20])
        ax.set_xlabel(r"$a^*$")
    axes[0].set_ylabel(r"$b^*$")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=np.array(CLASS_RGB[c]) / 255 * 0.62 + 0.38, ec="#555555", label=n.capitalize()) for c, n in classes]
               + [Line2D([], [], color="black", lw=0.9, label="80 % of labeled pixels"),
                  Line2D([], [], color="#0b3fb5", lw=1.3, ls="--", label="Healthy limit of a")],
               loc="outside lower center", ncol=5, frameon=False, fontsize=7.8, handlelength=1.6, columnspacing=1.3)
    save(plt, fig, "fig_prior_distance.pdf")


def fig_omissions(plt, t):
    """Q95 of the seven classifiers with all data and in the 12 analyses that omit one session or one tray (script 28)."""
    e = t["rgb_exclusions"].query("scope == 'both' and factor in ('baseline', 'session', 'plant')")
    rows = [("none", "All data")] + [(s, f"Without {s}") for s in SESSIONS] + [(f"plant_{i:02d}", f"Without tray {i}") for i in range(1, 9)]
    q = e.pivot(index="value", columns="method", values="q95_pp")
    fig, ax = plt.subplots(figsize=(6.9, 3.9), constrained_layout=True)
    S25._style(ax)
    ax.grid(False, axis="y")
    for y, (key, _) in enumerate(rows):
        lo, hi = q.loc[key, list(LOW)].max(), q.loc[key, list(HIGH)].min()
        ax.barh(y, hi - lo, left=lo, height=0.62, color="#e3e3e3", lw=0, zorder=1, label="Gap between groups" if y == 12 else None)
        ax.text((lo + hi) / 2, y, f"{hi - lo:.1f}", ha="center", va="center", fontsize=7.8, color=S25.INK, zorder=2)
        for m in LOW + HIGH:
            ax.plot(q.loc[key, m], y, S25.MARKERS[m], color=S25.COLORS[m], ms=5.6, mec="white", mew=0.6, zorder=3,
                    label={"m1_centroid": "M1-referenced"}.get(m, NAME[m]) if y == 0 else None)
    for y in (0.5, 4.5):
        ax.axhline(y, color=S25.INK2, lw=0.6)
    ax.set_yticks(range(len(rows)), [n for _, n in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 12)
    ax.set_xlabel(r"$Q_{95}$ (percentage points)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8, handletextpad=0.2)
    save(plt, fig, "fig_omissions.pdf")


def fig_comparison(plt, t):
    """Simulation percentiles by tray and paired classifier differences from script 26."""
    tm, mdc = t["classifier_tray_mdc95"], t["mdc95"].set_index("method")
    order = list(dict.fromkeys(tm.method))
    plants = sorted(tm.plant.unique())
    per = {m: tm[tm.method == m].set_index("plant").mdc95.loc[plants].to_numpy() for m in order}
    ci = {m: (mdc.mdc95_ci_low[m], mdc.mdc95_ci_high[m]) for m in order}
    short = NAME | {"m1_centroid": "M1-referenced"}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.55), constrained_layout=True)
    S26.draw_trays(axes[0], order, plants, per, mdc.mdc95, ci, short)
    S26.draw_matrix(axes[1], order, t["classifier_paired_differences"].to_dict("records"), short, fs=8.5)
    axes[0].set_ylabel(r"$Q_{95}$ (percentage points)")
    axes[0].legend(*[x[:1] for x in axes[0].get_legend_handles_labels()], frameon=False, fontsize=8, loc="upper left")
    letter(axes[0], "a"), letter(axes[1], "b")
    save(plt, fig, "fig_comparison.pdf")


def fig_decision_rules(plt, t):
    """Decomposition of the decision rules (script 30): Q95 of the 16 factorial rules, and Q95 against M1 severity."""
    d = t["decision_rule_drift"].set_index("rule")
    models = (("centroid", "Nearest centroid"), ("lda", "Shared covariance"), ("qda", "Class covariances"),
              ("gmm", "Three-component\nmixture"))
    series = ((("lab", "flat"), "L*a*b*, equal priors"), (("ab", "flat"), "a*b*, equal priors"),
              (("lab", "prior"), r"L*a*b*, prior$^{0.7}$"), (("ab", "prior"), r"a*b*, prior$^{0.7}$"))
    colour = {"flat": "#f47230", "prior": "#257de0"}
    marker = {"lab": "o", "ab": "D"}
    anchors = set(d.same_as_published.dropna().index)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4), constrained_layout=True, gridspec_kw=dict(width_ratios=(1, 1.05)))

    ax = axes[0]
    S25._style(ax)
    for j, ((space, prior), label) in enumerate(series):
        for i, (m, _) in enumerate(models):
            rule = f"{space}_{m}_{prior}"
            r, y = d.loc[rule], i + (j - 1.5) * 0.19
            ax.plot([r.q95_ci_low, r.q95_ci_high], [y, y], color=colour[prior], lw=1.6, solid_capstyle="round")
            ax.plot(r.q95, y, marker[space], color=colour[prior], ms=5.5, mec="white", mew=0.8, zorder=3,
                    label=label if i == 0 else None)
            if rule in anchors:
                ax.plot(r.q95, y, "o", ms=10, mfc="none", mec=S25.INK, mew=0.7, zorder=4)
    ax.set_yticks(range(len(models)), [n for _, n in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 11)
    ax.set_xlabel(r"$Q_{95}$ (percentage points)")
    ax.legend(frameon=False, fontsize=7.5, loc="center right", handletextpad=0.3, borderaxespad=0.2)
    letter(ax, "a")

    ax = axes[1]
    S25._style(ax)
    distinct = d[(d.family != "check") & ~d.index.isin(d.same_as_published.dropna())]
    published = [m for m in S24.METHODS if m in distinct.index or m in set(d.same_as_published.dropna())]
    twin = {p: r for r, p in d.same_as_published.dropna().items()}
    for group, rules, style in (("Factorial rules", distinct.index[distinct.family == "factorial"], dict(c="#9a9a9a", marker="o")),
                                ("Other new rules", distinct.index[distinct.family == "other"], dict(c=S25.INK, marker="s"))):
        rules = [r for r in rules if r not in twin.values()]
        ax.scatter(distinct.loc[rules, "severity_M1_median"], distinct.loc[rules, "q95"], s=22, edgecolor="white",
                   linewidth=0.6, zorder=3, label=group, **style)
    for m in published:
        r = d.loc[twin.get(m, m)]
        ax.scatter(r.severity_M1_median, r.q95, s=34, c=S25.COLORS[m], marker=S25.MARKERS[m], edgecolor="white",
                   linewidth=0.6, zorder=4, label=NAME[m] if m != "m1_centroid" else "M1-referenced")
    for rule, text, dx, dy in (("ab_lda_prior", r"a*b*, shared cov., prior$^{0.7}$", 5, -10),
                               ("one_class_a05", "one-class, 5 %", 6, -2), ("m1_qda_flat", "M1, class cov.", 6, -3),
                               ("nb_hsv_flat", "naive Bayes HSV", 6, -3)):
        ax.annotate(text, (d.loc[rule, "severity_M1_median"], d.loc[rule, "q95"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7, color=S25.INK2)
    ax.set_xlim(0, 31)
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("Median severity in M1 (%)")
    ax.set_ylabel(r"$Q_{95}$ (percentage points)")
    ax.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.35)
    letter(ax, "b")
    save(plt, fig, "fig_decision_rules.pdf")


def fig_trajectories(plt, t):
    u = t["severity_unperturbed"].query("method == 'hgb_v2'").set_index(["plant", "session"])["S"]
    mdc = float(t["mdc95"].set_index("method").loc["hgb_v2", "mdc95"])
    info = t["capture_colour_drift"].drop_duplicates("plant").set_index("plant")
    col, mk = S25.COLORS["hgb_v2"], "o"
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.9), sharex=True, sharey=True, constrained_layout=True)
    x = np.arange(4)
    for ax, p in zip(axes.ravel(), sorted(info.index)):
        S25._style(ax)
        s = np.array([u[(p, q)] for q in SESSIONS])
        ax.fill_between([-0.25, 3.25], s[0] - mdc, s[0] + mdc, color=col, alpha=0.22, lw=0)
        ax.plot(x, s, color=col, lw=1.5, marker=mk, ms=4.2, markeredgecolor="white", markeredgewidth=0.5)
        out = np.abs(s - s[0]) > mdc
        ax.plot(x[out], s[out], "o", ms=8.5, mfc="none", mec=S25.INK, mew=0.9)
        ax.set_title(f"{tray(p).capitalize()}, {info.variety[p].replace('CCN51', 'CCN 51')}\nCd {info.cd_dose_mg_L[p]:g} mg/L", fontsize=8.5, loc="left")
        ax.set_xticks(x, SESSIONS)
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(-3, 75)
    for ax in axes[:, 0]:
        ax.set_ylabel("Severity (%)")
    save(plt, fig, "fig_trajectories.pdf")


# ==========================================================================
# ALL
# ==========================================================================
def make_all(t):
    """Draws everything; returns the values that only the figures know."""
    plt = setup()
    recs = records()
    train = S24.training_pixels(verbose=False)
    clf = S24.build(verbose=False)
    fig_site(plt)
    fig_sessions(plt, recs)
    fig_label_masks(plt, recs)
    fig_mask_labels(plt, recs)
    fig_reference_points(plt, recs)
    L0 = fig_decision_regions(plt, clf, train)
    fig_drift_grid(plt, recs, t, clf)
    fig_floor_colour(plt, t)
    fig_motivation(plt, t)
    fig_slope(plt, t)
    fig_percentile(plt, t)
    fig_prior_distance(plt, t, train)
    fig_curves(plt, t)
    fig_canopy_classes(plt, recs, t, clf)
    fig_comparison(plt, t)
    fig_decision_rules(plt, t)
    fig_omissions(plt, t)
    fig_trajectories(plt, t)
    sw = assets(recs, t, clf)
    leafmask_assets(recs)
    facts = {"REGION_L": f"{L0:.0f}", "SWATCH_A": sw["A"], "SWATCH_B": sw["B"]}
    (ASSETS / "figure_values.json").write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    return facts
