"""
25_drift_sensitivity_mdc.py
===========================
Colour-drift sensitivity and minimum detectable change (MDC95) of the seven
RGB severity classifiers of script 24 -- the two central results of the
Plant Methods paper (drift-robustness ranking; MDC95 applied to the four
observed sessions), plus the motivation figure (reference colour shift
against leaf colour shift) and the EXIF covariates of every photo.

WHY
---
The RGB camera ran with AUTOMATIC white balance in all 32 photos (EXIF
WhiteBalance = 0; the camera's light-source estimate switches from Daylight
to Cloudy in M3; exposure compensation varies inside M2). Any change of leaf
colour between sessions therefore mixes plant change and camera/illumination
change. This script measures how much each classifier's severity moves when
ONLY the colour rendering changes.

THE DRIFT MODEL
---------------
A diagonal (von Kries) model in LINEAR light: drift multiplies the R, G, B
channels by gains g = (gR, gG, gB). For each sampled leaf pixel:

    sRGB uint8 -> linear -> x g -> re-encode sRGB, clip, quantize to uint8

(the 8-bit clipping and quantization of a real JPEG are kept). Severity is
re-computed and the drift effect is kappa_m(g) = S_m(g * I) - S_m(I).

TWO REFERENCE SURFACES IN EVERY PHOTO
-------------------------------------
  neutral  the grey CONCRETE FLOOR around the tarp: the largest connected
           region of low-saturation pixels (OpenCV S < 40, 110 <= V <= 235)
           outside the plant mask dilated by 31 px. Near-neutral, so all three
           channel gains are well determined. USED for the measured drifts
           (MDC95) and to size the controlled drifts.
  tarp     the blue tarp (H 100-135, S >= 40, V >= 55, no channel >= 250,
           outside the dilated plant mask). Kept because the plan's motivation
           figure uses it, and as a comparison only: its red channel is almost
           black (linear R 0.003-0.007, i.e. 10-18 DN in 8 bits), where one
           JPEG step changes linear R by ~8 %, so tarp-derived red gains are
           dominated by quantization noise. Tarp-based MDC95 = upper bound.
The colour of a surface in a photo = per-channel MEDIAN in linear light.
Camera white-balance gains act on the whole frame, so the floor measures
them even though it is not under the leaves; local differences of light
across the scene are a stated limitation (the bench test removes it).

PERTURBATIONS (all applied to every photo)
------------------------------------------
1. controlled         (sensitivity curves, Fig. 5): 6 log-gain directions x
                      2 signs x DELTAS, each sized so the pooled M1 neutral
                      reference shifts by exactly delta (Delta E*ab 1976):
     session-derived M2/M3/M4  mean over plants of log(neutral_s / neutral_M1);
                               + = towards that session's rendering
     blue-yellow               (1, 1, -2)/sqrt6;  + = yellower
     green-magenta             (-1, 2, -1)/sqrt6; + = greener
     exposure                  (1, 1, 1)/sqrt3;   + = brighter
   The chromatic axes keep the geometric-mean gain at 1 (no exposure part).
2. measured_pair      for every plant and ordered pair of its sessions (a, b):
                      g = neutral(p, b) / neutral(p, a); 96 REAL drifts.
3. measured_pair_chroma / measured_pair_exposure   the same 96 drifts split
                      into their chromatic part (gains divided by their
                      geometric mean) and their exposure part (the geometric
                      mean on all channels): what locking exposure, or locking
                      white balance, would leave.
4. measured_session   every photo vs the pooled M1 neutral (32 drifts), for
                      the plan's MDC formula.
5. measured_pair_tarp the 96 pair drifts measured on the tarp (upper bound).

THE NUMBERS
-----------
  sensitivity  beta_m = sum(delta |kappa|) / sum(delta^2) over the controlled
               chromatic perturbations (session-derived + both axes): severity
               points per unit of neutral Delta E. Exposure reported apart.
  MDC95        PRIMARY: 95th percentile of |kappa| over photos x measured
               pairs (neutral). A between-session change of severity smaller
               than this cannot be told apart from camera/illumination drift.
               Each pair IS a difference between two sessions, so no
               independence assumption is needed. ALSO: 1.96 x RMS over the
               pairs; the plan's formula 1.96 sqrt(2) RMS(kappa over measured
               sessions); the chromatic-only and exposure-only parts; and the
               tarp-based upper bound.
  CIs          cluster bootstrap over the 8 trays ("plants" in the code): BOOT
               resamples with replacement, fixed seed, percentile interval.
  observed     every plant's severity change between consecutive sessions and
               against M1, flagged above / below the method's MDC95.
               Descriptive: no significance test.

Each photo is evaluated on N_PIXELS leaf pixels drawn once (seed SEED +
CRC32 of the photo name) from the smoothed crop; the same pixels go through
every perturbation, so kappa is paired. Sampling SE of a severity < 0.4 pts.

OUTPUT  outputs/rgb_drift/
  tables/capture_colour_drift.csv      per photo: EXIF, neutral/tarp/leaf colour, Delta E vs M1
  tables/drift_motivation.csv          r(reference Delta E, leaf Delta E), 8 definitions, bootstrap CI
  tables/drift_perturbations.csv       every perturbation: kind, direction, gains, reference Delta E
  tables/drift_severity_long.csv       photo x method x perturbation: S and kappa
  tables/severity_unperturbed.csv      photo x method: S (sampled pixels)
  tables/drift_sensitivity.csv         method: beta (chromatic, per family, exposure) + CI, rank
  tables/mdc95.csv                     method: MDC95 (all definitions) + CI
  tables/observed_changes_vs_mdc.csv   plant x method x session pair: change, MDC95, exceeds
  figures/fig_drift_motivation.png             (paper Fig. 3)
  figures/fig_drift_sensitivity_curves.png     (paper Fig. 5)
  figures/fig_drift_ranking_mdc.png            (ranking + MDC95 with CIs)
  figures/fig_mdc_trajectories.png             (paper Fig. 6, HGB v2)
  figures/trajectories/fig_trajectories_<method>.png   (same, every method)

Usage (from pipeline/):  python 25_drift_sensitivity_mdc.py
Run time: ~30 min on 24 CPU cores (no GPU needed).
"""

import importlib.util
import time
import zlib
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).parent


def _import(path, name):
    """Loads a numbered script as a module (read only: its main() is not run)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S24 = _import(BASE / "24_rgb_severity_classifiers.py", "s24")
paths = S24.paths
METHODS, LABEL = S24.METHODS, S24.METHOD_LABEL
GREEN = S24.GREEN

SEED = 20261209                 # pixel sample: SEED + CRC32(photo)
BOOT_SEED = 20261209
BOOT = 2000
N_PIXELS = 20_000
DELTAS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
SESSION_ORDER = ("M1", "M2", "M3", "M4")
PLANT_MARGIN = 31               # px: plant mask dilated before taking any reference
TARP_H, TARP_S_MIN, TARP_V_MIN, TARP_MAX_DN = (100, 135), 40, 55, 250
NEUTRAL_S_MAX, NEUTRAL_V = 40, (110, 235)
MIN_REF_PX = 10_000
CHROMATIC = ("session-derived", "blue-yellow", "green-magenta")
FAMILIES = CHROMATIC + ("exposure",)
OBS_PAIRS = (("M1", "M2"), ("M2", "M3"), ("M3", "M4"), ("M1", "M3"), ("M1", "M4"))
MDC_KINDS = {"mdc95": "measured_pair", "mdc95_chromatic_only": "measured_pair_chroma",
             "mdc95_exposure_only": "measured_pair_exposure", "mdc95_tarp_upper_bound": "measured_pair_tarp"}

# reference categorical palette (validated: dataviz validate_palette.js, light surface),
# fixed order = METHODS order; markers as secondary encoding
COLORS = dict(zip(METHODS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")))
MARKERS = dict(zip(METHODS, ("o", "s", "D", "^", "v", "P", "X")))
SESSION_COLORS = {"M2": "#257de0", "M3": "#f47230", "M4": "#00b894"}
SESSION_MARKERS = {"M2": "o", "M3": "s", "M4": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

EXIF_TAGS = ("WhiteBalance", "LightSource", "ISOSpeedRatings", "ExposureTime",
             "ExposureBiasValue", "FNumber")
LIGHT_SOURCE = {0: "unknown", 1: "daylight", 2: "fluorescent", 3: "tungsten", 4: "flash",
                9: "fine weather", 10: "cloudy", 11: "shade"}


# ==========================================================================
# MEASUREMENT OF EACH PHOTO
# ==========================================================================
def read_exif(path):
    from PIL import ExifTags, Image
    tags = {v: k for k, v in ExifTags.TAGS.items()}
    ex = Image.open(path).getexif().get_ifd(0x8769)
    out = {t: (float(ex[tags[t]]) if ex.get(tags[t]) is not None else np.nan) for t in EXIF_TAGS}
    wb, ls = out["WhiteBalance"], out["LightSource"]
    out["white_balance"] = "?" if np.isnan(wb) else {0: "auto", 1: "manual"}.get(int(wb), "?")
    out["light_source"] = "?" if np.isnan(ls) else LIGHT_SOURCE.get(int(ls), str(ls))
    return out


def reference_masks(img, plant):
    """(neutral, tarp) boolean masks of one photo."""
    near = cv2.dilate(plant.astype(np.uint8), np.ones((PLANT_MARGIN, PLANT_MARGIN), np.uint8)) > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    tarp = ((~near) & (H >= TARP_H[0]) & (H <= TARP_H[1]) & (S >= TARP_S_MIN) & (V >= TARP_V_MIN)
            & (img.max(2) < TARP_MAX_DN))
    grey = (~near) & (S < NEUTRAL_S_MAX) & (V >= NEUTRAL_V[0]) & (V <= NEUTRAL_V[1])
    n, cc, st, _ = cv2.connectedComponentsWithStats(grey.astype(np.uint8), connectivity=8)
    neutral = (cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else grey
    return neutral, tarp


def median_linear(px):
    return np.median(S24.srgb_to_linear(px), axis=0)


def measure(rec):
    img, mask, col = S24.load_capture(rec)
    plant = mask > 0
    neutral, tarp = reference_masks(img, plant)
    for name, m in (("neutral", neutral), ("tarp", tarp)):
        if m.sum() < MIN_REF_PX:
            raise SystemExit(f"[!] Only {m.sum()} {name} pixels in {rec['photo']}")
    pm = col["pm"]
    idx = np.flatnonzero(pm.ravel())
    rng = np.random.default_rng(SEED + zlib.crc32(rec["photo"].encode()))
    sel = np.sort(rng.choice(idx, min(N_PIXELS, idx.size), replace=False))
    return dict(rec, exif=read_exif(rec["path"]),
                neutral_lin=median_linear(img[neutral]), neutral_pct=100.0 * neutral.mean(),
                tarp_lin=median_linear(img[tarp]), tarp_pct=100.0 * tarp.mean(),
                green_lin=median_linear(img[mask == GREEN]), leaf_lin=median_linear(img[plant]),
                n_leaf=int(plant.sum()), px=col["crop"].reshape(-1, 3)[sel])


# ==========================================================================
# DRIFT DIRECTIONS AND SIZING
# ==========================================================================
def lab1(lin):
    return S24.lab_of_linear(np.asarray(lin, np.float32).reshape(1, 3))[0]


def delta_e(lin_a, lin_b):
    return float(np.linalg.norm(lab1(lin_a) - lab1(lin_b)))


def size_along(u, delta, ref):
    """t >= 0 such that the gains exp(t u) shift the reference colour by delta (Delta E 1976)."""
    from scipy.optimize import brentq
    f = lambda t: delta_e(ref, np.clip(np.exp(t * u) * ref, 0, 1)) - delta
    hi = 0.05
    while f(hi) < 0:
        hi *= 2
        if hi > 16:
            return np.nan
    return brentq(f, 0.0, hi, xtol=1e-7)


def build_perturbations(caps):
    by = {(c["plant"], c["session"]): c for c in caps}
    plants = sorted({c["plant"] for c in caps})
    ref = np.median(np.stack([by[(p, "M1")]["neutral_lin"] for p in plants]), axis=0)
    dirs = []
    for s in ("M2", "M3", "M4"):
        lg = np.mean([np.log(by[(p, s)]["neutral_lin"] / by[(p, "M1")]["neutral_lin"]) for p in plants], axis=0)
        dirs.append(("session-derived", f"session_{s}", lg / np.linalg.norm(lg)))
    dirs += [("blue-yellow", "blue-yellow", np.array([1, 1, -2]) / np.sqrt(6)),
             ("green-magenta", "green-magenta", np.array([-1, 2, -1]) / np.sqrt(6)),
             ("exposure", "exposure", np.array([1, 1, 1]) / np.sqrt(3))]

    perts = []

    def add(kind, gains, ref_dE, family="", direction="", sign=0, delta=np.nan, plant="", pair=""):
        perts.append(dict(id=len(perts), kind=kind, family=family, direction=direction, sign=sign,
                          delta=delta, plant=plant, pair=pair, gains=np.asarray(gains, float),
                          ref_dE=ref_dE))

    add("identity", np.ones(3), 0.0, delta=0.0)
    for fam, name, u in dirs:
        for sign in (+1, -1):
            for d in DELTAS:
                t = size_along(sign * u, d, ref)
                if np.isnan(t):
                    print(f"    [!] {name} sign {sign:+d} cannot reach Delta E {d}: skipped")
                    continue
                g = np.exp(t * sign * u)
                add("controlled", g, delta_e(ref, np.clip(g * ref, 0, 1)), fam, name, sign, d)
    for p in plants:
        for a, b in permutations(SESSION_ORDER, 2):
            na, nb = by[(p, a)]["neutral_lin"], by[(p, b)]["neutral_lin"]
            g = nb / na
            gm = float(np.exp(np.mean(np.log(g))))
            pair = f"{a}->{b}"
            add("measured_pair", g, delta_e(na, nb), plant=p, pair=pair)
            add("measured_pair_chroma", g / gm, delta_e(na, np.clip(na * g / gm, 0, 1)), plant=p, pair=pair)
            add("measured_pair_exposure", np.full(3, gm), delta_e(na, np.clip(na * gm, 0, 1)), plant=p, pair=pair)
            ta, tb = by[(p, a)]["tarp_lin"], by[(p, b)]["tarp_lin"]
            add("measured_pair_tarp", tb / ta, delta_e(ta, tb), plant=p, pair=pair)
    for c in caps:
        add("measured_session", c["neutral_lin"] / ref, delta_e(ref, c["neutral_lin"]),
            plant=c["plant"], pair=c["session"])
    return perts, ref


# ==========================================================================
# SEVERITY UNDER EVERY PERTURBATION
# ==========================================================================
def severities(clf, cap, G):
    """(len(METHODS), P) severities of one photo under the P gain vectors G."""
    lin = S24.srgb_to_linear(cap["px"])
    out = np.empty((len(METHODS), len(G)))
    pert = S24.linear_to_srgb_u8(lin[None, :, :] * G[:, None, :].astype(np.float32)).reshape(-1, 3)
    for i, m in enumerate(METHODS):
        cls = clf.predict(m, pert, cap["plant"]).reshape(len(G), -1)
        out[i] = 100.0 * (cls != GREEN).mean(axis=1)
    return out


# ==========================================================================
# STATISTICS
# ==========================================================================
def boot_plants(plants, stat, rng):
    """Percentile 95 % CI of stat(list_of_plants) over BOOT plant resamples."""
    vals = []
    for _ in range(BOOT):
        v = stat(list(rng.choice(plants, len(plants), replace=True)))
        if np.isfinite(v):
            vals.append(v)
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def slope_through_origin(d, k):
    d, k = np.asarray(d, float), np.abs(np.asarray(k, float))
    return float((d * k).sum() / (d * d).sum()) if len(d) else np.nan


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


# ==========================================================================
# FIGURES
# ==========================================================================
def _style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_motivation(pts, motiv_rows, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), constrained_layout=True)
    for ax, ref, title in ((axes[0], "tarp", "blue tarp (the plan's reference)"),
                           (axes[1], "neutral", "neutral grey floor")):
        _style(ax)
        for s in ("M2", "M3", "M4"):
            q = [x for x in pts if x["session"] == s]
            ax.scatter([x[f"{ref}_dE"] for x in q], [x["green_dE"] for x in q], s=42,
                       marker=SESSION_MARKERS[s], color=SESSION_COLORS[s], edgecolor="white",
                       linewidth=1.2, label=f"{s} vs M1", zorder=3)
        txt = [f"{r['sessions']}: r = {r['r']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}], n = {r['n']}"
               for r in motiv_rows if r["reference"] == ref and r["leaf_pixels"] == "healthy"]
        ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=7.5, color=INK)
        ax.set_xlabel(f"{ref} colour shift vs same tray's M1 (ΔE*ab)", fontsize=9, color=INK)
        ax.set_ylabel("healthy-leaf colour shift vs M1 (ΔE*ab)", fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Reference colour shift against healthy-leaf colour shift (each tray, each session vs M1)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_curves(med, out):
    """med[(method, family, signed delta)] = median kappa."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), sharey=True, constrained_layout=True)
    axes = axes.ravel()
    titles = {"session-derived": "session-derived (M2, M3, M4 pooled)\n+ = towards the session's colour",
              "blue-yellow": "blue ↔ yellow axis\n+ = yellower",
              "green-magenta": "green ↔ magenta axis\n+ = greener",
              "exposure": "exposure (all channels)\n+ = brighter"}
    for ax, fam in zip(axes, FAMILIES):
        _style(ax)
        ax.axhline(0, color=INK2, lw=0.8)
        for m in METHODS:
            xs = sorted(x for (mm, ff, x) in med if mm == m and ff == fam)
            ax.plot(xs, [med[(m, fam, x)] for x in xs], color=COLORS[m], lw=2, marker=MARKERS[m], ms=5,
                    markeredgecolor="white", markeredgewidth=0.8, label=LABEL[m])
        ax.set_title(titles[fam], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("signed neutral-reference shift (ΔE*ab)", fontsize=8.5, color=INK)
    for ax in (axes[0], axes[2]):
        ax.set_ylabel("change of severity κ (points)\nmedian over 32 photos", fontsize=8.5, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Drift-sensitivity curves: severity change caused by colour drift alone",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_ranking(sens_rows, mdc_rows, out):
    import matplotlib.pyplot as plt
    order = [r["method"] for r in sorted(sens_rows, key=lambda r: r["beta_chromatic"])]
    S = {r["method"]: r for r in sens_rows}
    M = {r["method"]: r for r in mdc_rows}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for ax, src, key, lo, hi, xl in (
            (axes[0], S, "beta_chromatic", "beta_ci_low", "beta_ci_high",
             "sensitivity β (severity points per neutral ΔE)"),
            (axes[1], M, "mdc95", "mdc95_ci_low", "mdc95_ci_high",
             "MDC95 (severity points), measured between-session drift")):
        _style(ax)
        for i, m in enumerate(order):
            r = src[m]
            ax.plot([r[lo], r[hi]], [i, i], color=COLORS[m], lw=2, solid_capstyle="round")
            ax.plot(r[key], i, marker=MARKERS[m], color=COLORS[m], ms=8, markeredgecolor="white",
                    markeredgewidth=1.2, zorder=3)
            ax.text(r[hi], i, f"  {r[key]:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlabel(xl, fontsize=8.5, color=INK)
        ax.set_xlim(left=0)
    axes[0].set_yticks(range(len(order)), [LABEL[m] for m in order], fontsize=8.5, color=INK)
    fig.suptitle("Drift robustness (most robust at the bottom); bars = tray-level bootstrap 95 % CI",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_trajectories(U, mdc, method, plants, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex=True, constrained_layout=True)
    x = np.arange(len(SESSION_ORDER))
    for ax, p in zip(axes.ravel(), plants):
        _style(ax)
        s = [U[(p, ss, method)] for ss in SESSION_ORDER]
        ax.fill_between([-0.2, 3.2], s[0] - mdc, s[0] + mdc, color=COLORS[method], alpha=0.15, lw=0,
                        label=f"M1 ± MDC95 ({mdc:.1f} pts)")
        ax.plot(x, s, color=COLORS[method], lw=2, marker=MARKERS[method], ms=6, markeredgecolor="white")
        for i in range(1, 4):
            if abs(s[i] - s[0]) > mdc:
                ax.plot(x[i], s[i], marker="o", ms=11, mfc="none", mec=INK, mew=1.2)
        ax.set_title(f"{p}  ·  {S24.VARIETY[p]}  ·  Cd {S24.DOSE[p]:g} mg/L", fontsize=9,
                     color=INK, loc="left")
        ax.set_xticks(x, SESSION_ORDER)
        ax.set_xlim(-0.2, 3.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("severity (%)", fontsize=8.5, color=INK)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle(f"{LABEL[method]}: severity per tray and session. Shaded = changes from M1 that drift "
                 f"alone can produce; circled = change exceeds MDC95. M4 is RGB only, another day.",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    t0 = time.time()
    tables, figs = paths.rgb_drift("tables"), paths.rgb_drift("figures")
    clf = S24.build()

    print("[*] Measuring the 32 photos (references, leaf colour, EXIF, pixel sample) ...", flush=True)
    caps = []
    for rec in S24.photos():
        c = measure(rec)
        caps.append(c)
        n = c["neutral_lin"]
        print(f"    {c['plant']} {c['session']}  neutral {c['neutral_pct']:4.1f} % (R/G {n[0] / n[1]:.3f}, "
              f"B/G {n[2] / n[1]:.3f})  tarp {c['tarp_pct']:4.1f} %  WB {c['exif']['white_balance']}  "
              f"light {c['exif']['light_source']}", flush=True)
    by = {(c["plant"], c["session"]): c for c in caps}
    plants = sorted({c["plant"] for c in caps})

    # --- per-photo colour table and the motivation correlations ----------
    cap_rows, pts = [], []
    for c in caps:
        m1 = by[(c["plant"], "M1")]
        nl, tl, gl, ll = (lab1(c[k]) for k in ("neutral_lin", "tarp_lin", "green_lin", "leaf_lin"))
        e = c["exif"]
        row = {"plant": c["plant"], "variety": S24.VARIETY[c["plant"]], "cd_dose_mg_L": S24.DOSE[c["plant"]],
               "visit": c["visit"], "session": c["session"], "photo": c["photo"],
               "white_balance": e["white_balance"], "light_source": e["light_source"],
               "iso": e["ISOSpeedRatings"], "exposure_time_s": e["ExposureTime"],
               "exposure_bias_ev": e["ExposureBiasValue"], "f_number": e["FNumber"],
               "neutral_px_pct_of_frame": round(c["neutral_pct"], 2),
               "neutral_L": round(nl[0], 2), "neutral_a": round(nl[1], 2), "neutral_b": round(nl[2], 2),
               "neutral_R_over_G": round(float(c["neutral_lin"][0] / c["neutral_lin"][1]), 4),
               "neutral_B_over_G": round(float(c["neutral_lin"][2] / c["neutral_lin"][1]), 4),
               "tarp_px_pct_of_frame": round(c["tarp_pct"], 2),
               "tarp_L": round(tl[0], 2), "tarp_a": round(tl[1], 2), "tarp_b": round(tl[2], 2),
               "tarp_lin_R": round(float(c["tarp_lin"][0]), 5), "tarp_lin_G": round(float(c["tarp_lin"][1]), 5),
               "tarp_lin_B": round(float(c["tarp_lin"][2]), 5),
               "healthy_leaf_L": round(gl[0], 2), "healthy_leaf_a": round(gl[1], 2), "healthy_leaf_b": round(gl[2], 2),
               "leaf_L": round(ll[0], 2), "leaf_a": round(ll[1], 2), "leaf_b": round(ll[2], 2),
               "neutral_dE_vs_M1": round(delta_e(m1["neutral_lin"], c["neutral_lin"]), 3),
               "tarp_dE_vs_M1": round(delta_e(m1["tarp_lin"], c["tarp_lin"]), 3),
               "healthy_leaf_dE_vs_M1": round(delta_e(m1["green_lin"], c["green_lin"]), 3),
               "leaf_dE_vs_M1": round(delta_e(m1["leaf_lin"], c["leaf_lin"]), 3),
               "n_leaf_px": c["n_leaf"], "n_sampled_px": len(c["px"])}
        cap_rows.append(row)
        if c["session"] != "M1":
            pts.append({"plant": c["plant"], "session": c["session"], "neutral_dE": row["neutral_dE_vs_M1"],
                        "tarp_dE": row["tarp_dE_vs_M1"], "green_dE": row["healthy_leaf_dE_vs_M1"],
                        "leaf_dE": row["leaf_dE_vs_M1"]})
    S24.write_csv(tables / "capture_colour_drift.csv", cap_rows)

    rng = np.random.default_rng(BOOT_SEED)
    motiv_rows = []
    for ref in ("tarp", "neutral"):
        for leaf, key in (("healthy", "green_dE"), ("all leaf", "leaf_dE")):
            for sname, sess in (("M2-M4", ("M2", "M3", "M4")), ("M2-M3 (without M4)", ("M2", "M3"))):
                def stat(pl, ref=ref, key=key, sess=sess):
                    q = [x for p in pl for x in pts if x["plant"] == p and x["session"] in sess]
                    return pearson([x[f"{ref}_dE"] for x in q], [x[key] for x in q])
                lo, hi = boot_plants(plants, stat, rng)
                motiv_rows.append({"reference": ref, "leaf_pixels": leaf, "sessions": sname,
                                   "n": sum(x["session"] in sess for x in pts), "r": round(stat(plants), 3),
                                   "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
                print(f"    r({ref} dE, {leaf} dE) {sname:20s} = {motiv_rows[-1]['r']:+.2f} "
                      f"[{lo:+.2f}, {hi:+.2f}]", flush=True)
    S24.write_csv(tables / "drift_motivation.csv", motiv_rows)
    fig_motivation(pts, motiv_rows, figs / "fig_drift_motivation.png")

    # --- perturbations -------------------------------------------------------
    perts, ref = build_perturbations(caps)
    G = np.stack([q["gains"] for q in perts])
    S24.write_csv(tables / "drift_perturbations.csv", [
        {"id": q["id"], "kind": q["kind"], "family": q["family"], "direction": q["direction"],
         "sign": q["sign"], "delta_target": q["delta"], "plant": q["plant"], "pair_or_session": q["pair"],
         "gain_R": round(float(q["gains"][0]), 5), "gain_G": round(float(q["gains"][1]), 5),
         "gain_B": round(float(q["gains"][2]), 5), "reference_dE": round(q["ref_dE"], 3)} for q in perts])
    for kind in ("measured_pair", "measured_pair_chroma", "measured_pair_exposure", "measured_pair_tarp"):
        d = [q["ref_dE"] for q in perts if q["kind"] == kind]
        print(f"[*] {kind:24s} reference Delta E: median {np.median(d):5.1f}  95th pct "
              f"{np.percentile(d, 95):5.1f}  max {max(d):5.1f}", flush=True)
    print(f"[*] {len(perts)} perturbations per photo", flush=True)

    # --- severities ------------------------------------------------------------
    long_rows, unpert, kappa = [], [], {}
    for ci, c in enumerate(caps):
        t1 = time.time()
        sev = severities(clf, c, G)
        for mi, m in enumerate(METHODS):
            k = sev[mi] - sev[mi, 0]
            kappa[(m, ci)] = k
            unpert.append({"plant": c["plant"], "session": c["session"], "visit": c["visit"], "method": m,
                           "S": round(float(sev[mi, 0]), 3)})
            for q in perts[1:]:
                long_rows.append({"plant": c["plant"], "session": c["session"], "method": m,
                                  "perturbation_id": q["id"], "kind": q["kind"], "family": q["family"],
                                  "direction": q["direction"], "sign": q["sign"], "delta": q["delta"],
                                  "reference_dE": round(q["ref_dE"], 3), "S": round(float(sev[mi, q["id"]]), 3),
                                  "kappa": round(float(k[q["id"]]), 3)})
        print(f"    {c['plant']} {c['session']}: " + " ".join(f"{m.split('_')[0][:5]} {sev[i, 0]:5.1f}"
              for i, m in enumerate(METHODS)) + f"  ({time.time() - t1:.0f} s)", flush=True)
    S24.write_csv(tables / "drift_severity_long.csv", long_rows)
    S24.write_csv(tables / "severity_unperturbed.csv", unpert)

    # --- sensitivity ------------------------------------------------------------
    plant_caps = {p: [i for i, c in enumerate(caps) if c["plant"] == p] for p in plants}
    ctrl = [q for q in perts if q["kind"] == "controlled"]

    def beta(m, pl, fams):
        ids = np.array([q["id"] for q in ctrl if q["family"] in fams])
        d = np.array([q["ref_dE"] for q in ctrl if q["family"] in fams])
        k = np.concatenate([kappa[(m, ci)][ids] for p in pl for ci in plant_caps[p]])
        return slope_through_origin(np.tile(d, len(k) // len(d)), k)

    sens_rows = []
    for m in METHODS:
        lo, hi = boot_plants(plants, lambda pl, m=m: beta(m, pl, CHROMATIC), rng)
        elo, ehi = boot_plants(plants, lambda pl, m=m: beta(m, pl, ("exposure",)), rng)
        row = {"method": m, "label": LABEL[m], "beta_chromatic": round(beta(m, plants, CHROMATIC), 4),
               "beta_ci_low": round(lo, 4), "beta_ci_high": round(hi, 4)}
        for fam in FAMILIES:
            row[f"beta_{fam.replace('-', '_')}"] = round(beta(m, plants, (fam,)), 4)
        row["beta_exposure_ci_low"], row["beta_exposure_ci_high"] = round(elo, 4), round(ehi, 4)
        sens_rows.append(row)
    for rank, r in enumerate(sorted(sens_rows, key=lambda r: r["beta_chromatic"]), 1):
        r["rank_most_robust_first"] = rank
    S24.write_csv(tables / "drift_sensitivity.csv", sens_rows)

    med = {}
    for m in METHODS:
        for q in ctrl:
            key = (m, q["family"], q["sign"] * q["delta"])
            med.setdefault(key, []).extend(kappa[(m, ci)][q["id"]] for ci in range(len(caps)))
    med = {k: float(np.median(v)) for k, v in med.items()}

    # --- MDC95 ------------------------------------------------------------------
    ids_of = {kind: np.array([q["id"] for q in perts if q["kind"] == kind])
              for kind in set(MDC_KINDS.values()) | {"measured_session"}}

    def pooled(m, pl, kind):
        return np.concatenate([kappa[(m, ci)][ids_of[kind]] for p in pl for ci in plant_caps[p]])

    mdc_rows = []
    for m in METHODS:
        row = {"method": m, "label": LABEL[m]}
        for col, kind in MDC_KINDS.items():
            f = lambda pl, m=m, kind=kind: float(np.percentile(np.abs(pooled(m, pl, kind)), 95))
            lo, hi = boot_plants(plants, f, rng)
            row[col], row[f"{col}_ci_low"], row[f"{col}_ci_high"] = round(f(plants), 3), round(lo, 3), round(hi, 3)
        rms = lambda pl, m=m: 1.96 * float(np.sqrt(np.mean(pooled(m, pl, "measured_pair") ** 2)))
        plan = lambda pl, m=m: 1.96 * np.sqrt(2) * float(np.sqrt(np.mean(pooled(m, pl, "measured_session") ** 2)))
        row["mdc95_1p96_rms_pairs"] = round(rms(plants), 3)
        row["mdc95_plan_formula"] = round(plan(plants), 3)
        lo, hi = boot_plants(plants, plan, rng)
        row["plan_ci_low"], row["plan_ci_high"] = round(lo, 3), round(hi, 3)
        row["n_photos"], row["n_measured_pairs"] = len(caps), len(ids_of["measured_pair"])
        mdc_rows.append(row)
    S24.write_csv(tables / "mdc95.csv", mdc_rows)
    MDC = {r["method"]: r["mdc95"] for r in mdc_rows}

    # --- observed changes vs MDC95 ------------------------------------------------
    U = {(r["plant"], r["session"], r["method"]): r["S"] for r in unpert}
    obs = []
    for p in plants:
        for m in METHODS:
            for a, b in OBS_PAIRS:
                ch = U[(p, b, m)] - U[(p, a, m)]
                obs.append({"plant": p, "variety": S24.VARIETY[p], "cd_dose_mg_L": S24.DOSE[p], "method": m,
                            "from": a, "to": b, "S_from": U[(p, a, m)], "S_to": U[(p, b, m)],
                            "change_pts": round(ch, 3), "mdc95": MDC[m], "exceeds_mdc95": abs(ch) > MDC[m],
                            "note": "M4 is RGB only, another day" if b == "M4" else ""})
    S24.write_csv(tables / "observed_changes_vs_mdc.csv", obs)

    # --- figures ----------------------------------------------------------------
    fig_curves(med, figs / "fig_drift_sensitivity_curves.png")
    fig_ranking(sens_rows, mdc_rows, figs / "fig_drift_ranking_mdc.png")
    tdir = figs / "trajectories"
    tdir.mkdir(exist_ok=True)
    for m in METHODS:
        fig_trajectories(U, MDC[m], m, plants, tdir / f"fig_trajectories_{m}.png")
    fig_trajectories(U, MDC["hgb_v2"], "hgb_v2", plants, figs / "fig_mdc_trajectories.png")

    # --- summary ------------------------------------------------------------------
    print("\n=== Drift sensitivity and MDC95 (tray-bootstrap 95 % CI) ===")
    print(f"{'method':24s} {'beta pts/dE':>20s} {'expo':>6s} {'MDC95 neutral pairs':>22s} {'chroma':>7s} "
          f"{'expo':>6s} {'tarp':>6s} {'plan':>6s} {'> MDC':>9s}")
    for r in sorted(sens_rows, key=lambda r: r["beta_chromatic"]):
        m = r["method"]
        md = next(x for x in mdc_rows if x["method"] == m)
        n_ex = sum(o["exceeds_mdc95"] for o in obs if o["method"] == m)
        print(f"{LABEL[m]:24s} {r['beta_chromatic']:6.3f} [{r['beta_ci_low']:.3f},{r['beta_ci_high']:.3f}] "
              f"{r['beta_exposure']:6.3f} {md['mdc95']:6.2f} [{md['mdc95_ci_low']:5.2f},{md['mdc95_ci_high']:5.2f}] "
              f"{md['mdc95_chromatic_only']:7.2f} {md['mdc95_exposure_only']:6.2f} "
              f"{md['mdc95_tarp_upper_bound']:6.2f} {md['mdc95_plan_formula']:6.2f} {n_ex:3d} of 40")
    print(f"\n[OK] tables in {tables}\n     figures in {figs}\n     {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
