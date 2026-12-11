"""
build_manuscript.py
===================
Builds the Plant Methods manuscript from its template:

    manuscript/manuscript.template.tex  ->  manuscript/manuscript.tex + .pdf
    result tables and masks             ->  manuscript/figures/fig1-4

Every number of the Results is read from pipeline/outputs/rgb_drift/tables/
(scripts 24-25), so the manuscript can be rebuilt after script 25 is re-run.
`@@NAME@@` in the template is replaced by values()["NAME"]; an unknown name
stops the build. manuscript.tex is generated: edit the template.

Figures are redrawn here for print (no titles inside, "tray" instead of
"plant", trays on one common scale). They use the palette and markers of
script 25 and only its result tables. Differences from its drafts:
  fig3  one panel per session direction. The draft pools M2, M3 and M4, whose
        effects have opposite signs, so the pooled median hides them.
  fig4  same vertical scale in the eight panels.

Usage:  py docs/paper/build_manuscript.py [--no-figures] [--no-pdf]
"""

import argparse
import importlib.util
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MS = HERE / "manuscript"
FIGS = MS / "figures"


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


paths = _import(ROOT / "pipeline" / "paths.py", "paths")
T = paths.rgb_drift("tables")

LOW = ("hsv_hue_rule", "gaussian_mixture", "rbf_svm", "hgb_v2")          # first group
HIGH = ("ycbcr_centroid", "cielab_centroid", "m1_centroid")              # centroid group
NAME = {"hsv_hue_rule": "Hue rule", "cielab_centroid": "CIELAB centroid", "ycbcr_centroid": "CbCr centroid",
        "gaussian_mixture": "Gaussian mixture", "rbf_svm": "RBF SVM", "hgb_v2": "HGB",
        "m1_centroid": "M1-referenced centroid"}
SESSIONS = ("M1", "M2", "M3", "M4")
FIG1_TRAYS = ("plant_01", "plant_06")                                    # the two Cd-free controls


# ==========================================================================
# NUMBERS
# ==========================================================================
def num(x, d=1):
    s = f"{float(x):.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def rng(values, d=1):
    """'low--high' of a set of values."""
    v = [float(x) for x in values]
    return f"{num(min(v), d)}--{num(max(v), d)}"


def ci(lo, hi, d=1):
    return f"{num(lo, d)} to {num(hi, d)}"


def tray(plant):
    return f"tray {int(plant[-2:])}"


def load():
    t = {n: pd.read_csv(T / f"{n}.csv") for n in
         ("capture_colour_drift", "classifier_definitions", "drift_motivation", "drift_perturbations",
          "drift_sensitivity", "mdc95", "observed_changes_vs_mdc", "severity_unperturbed", "drift_severity_long")}
    ctrl = t["drift_severity_long"].query("kind == 'controlled'").copy()
    ctrl["x"] = ctrl["sign"] * ctrl["delta"]
    t["median_kappa"] = ctrl.groupby(["direction", "method", "x"])["kappa"].median()
    return t


def values(t):
    v = {}
    caps, pert = t["capture_colour_drift"], t["drift_perturbations"]
    sens, mdc = t["drift_sensitivity"].set_index("method"), t["mdc95"].set_index("method")
    obs, med = t["observed_changes_vs_mdc"], t["median_kappa"]
    sev = t["severity_unperturbed"].pivot_table(index=["plant", "session"], columns="method", values="S")

    # methods: acquisition, reference surfaces, leaf mask, classifiers
    v["F_MIN"], v["F_MAX"] = num(caps.f_number.min()), num(caps.f_number.max())
    v["NEU_PCT_MIN"], v["NEU_PCT_MAX"] = (num(f(caps.neutral_px_pct_of_frame), 0) for f in (min, max))
    v["TARP_R_MIN"], v["TARP_R_MAX"] = num(caps.tarp_lin_R.min(), 4), num(caps.tarp_lin_R.max(), 4)
    import json
    cv = json.loads((paths.CLASSIFIER / "models" / "contour_cv_summary.json").read_text(encoding="utf-8"))["methods"]
    v["IOU_V3"], v["IOU_SAM"] = num(cv["v3"]["iou"], 3), num(cv["sam_tuned"]["iou"], 3)
    d = t["classifier_definitions"]
    get = lambda m, p: d[(d.method == m) & d.parameter.str.startswith(p)]["value"].iloc[0]
    for k, c in (("H", "healthy"), ("C", "chlorotic"), ("N", "necrotic")):
        for tag, m in (("LAB", "cielab_centroid"), ("CC", "ycbcr_centroid")):
            v[f"{tag}_{k}"] = ", ".join(num(x) for x in get(m, f"centroid {c}").split(","))
    sample = [int(x) for x in re.search(r"balanced sample = \[(.*?)\]", get("hgb_v2", "training labels")).group(1).split(",")]
    v["N_SAMPLE"] = f"{sum(sample):,}".replace(",", r"\,")

    # measured drift
    for s in ("M2", "M3", "M4"):
        v[f"NEU_{s}"] = num(caps[caps.session == s].neutral_dE_vs_M1.mean())
    x = caps[caps.session != "M1"].neutral_dE_vs_M1
    v["NEU_MIN"], v["NEU_MAX"] = num(x.min()), num(x.max())
    pair = pert[pert.kind == "measured_pair"].reference_dE
    v["PAIR_MED"], v["PAIR_P95"] = num(pair.median()), num(pair.quantile(0.95))
    for s in SESSIONS:
        q = caps[caps.session == s]
        v[f"BG_{s}"], v[f"RG_{s}"] = rng(q.neutral_B_over_G, 2), rng(q.neutral_R_over_G, 2)
    mot = t["drift_motivation"].set_index(["reference", "leaf_pixels", "sessions"])
    for ref, R in (("neutral", "N"), ("tarp", "T")):
        for s, S in (("M2-M4", "ALL"), ("M2-M3 (without M4)", "NOM4")):
            r = mot.loc[(ref, "healthy", s)]
            v[f"R_{R}_{S}"], v[f"CI_{R}_{S}"] = num(r.r, 2), ci(r.ci_low, r.ci_high, 2)

    # sensitivity and MDC95
    low, high = list(LOW), list(HIGH)
    if sens.loc[low].beta_ci_high.max() >= sens.loc[high].beta_ci_low.min() \
            or mdc.loc[low].mdc95_ci_high.max() >= mdc.loc[high].mdc95_ci_low.min():
        raise SystemExit("[!] The two groups' CIs overlap now: the two-group text of the Results must be rewritten")
    v["BETA_LOW"], v["BETA_HIGH"] = rng(sens.loc[low].beta_chromatic, 2), rng(sens.loc[high].beta_chromatic, 2)
    v["MDC_LOW"], v["MDC_HIGH"] = rng(mdc.loc[low].mdc95), rng(mdc.loc[high].mdc95)
    h = mdc.loc["hgb_v2"]
    v["MDC_HGB"], v["MDC_HGB_CI"] = num(h.mdc95), ci(h.mdc95_ci_low, h.mdc95_ci_high)
    v["WB_LOW"], v["EXP_LOW"] = rng(mdc.loc[low].mdc95_chromatic_only), rng(mdc.loc[low].mdc95_exposure_only)
    for k, m in (("LAB", "cielab_centroid"), ("M1", "m1_centroid"), ("CC", "ycbcr_centroid")):
        v[f"EXPO_{k}"], v[f"WBO_{k}"] = num(mdc.loc[m].mdc95_exposure_only), num(mdc.loc[m].mdc95_chromatic_only)
    v["TARP_MDC"] = rng(mdc.mdc95_tarp_upper_bound)
    v["PLAN_LOW"], v["PLAN_HIGH"] = rng(mdc.loc[low].mdc95_plan_formula), rng(mdc.loc[high].mdc95_plan_formula)
    rows = []
    for m in sens.sort_values("beta_chromatic").index:
        s, q = sens.loc[m], mdc.loc[m]
        rows.append(f"{NAME[m]} & {num(s.beta_chromatic, 2)} [{num(s.beta_ci_low, 2)}, {num(s.beta_ci_high, 2)}] & "
                    f"{num(s.beta_exposure, 2)} & {num(q.mdc95)} [{num(q.mdc95_ci_low)}, {num(q.mdc95_ci_high)}] & "
                    f"{num(q.mdc95_chromatic_only)} & {num(q.mdc95_exposure_only)}" + r"\\")
    v["TABLE_DRIFT"] = "\n".join(rows)

    # sensitivity curves: medians at +-14 (and the largest anywhere on blue-yellow)
    at = lambda direction, x, ms: [abs(med[(direction, m, x)]) for m in ms]
    every = low + high
    v["MAG_MIN"], v["MAG_MAX"] = (num(f(at("green-magenta", -14.0, every))) for f in (min, max))
    v["GRN_MIN"], v["GRN_MAX"] = (num(f(at("green-magenta", 14.0, every))) for f in (min, max))
    v["BY_LOW_MAX"] = num(max(abs(med[("blue-yellow", m)]).max() for m in low))
    v["M4_LOW_MIN"], v["M4_LOW_MAX"] = (num(f(at("session_M4", 14.0, low))) for f in (min, max))
    v["M3_LOW_MIN"], v["M3_LOW_MAX"] = (num(f(at("session_M3", 14.0, low))) for f in (min, max))
    v["EXP_LAB"], v["EXP_M1"] = (num(med[("exposure", m, 14.0)]) for m in ("cielab_centroid", "m1_centroid"))
    signs = [(med[("green-magenta", m, -14.0)] > 0 > med[("green-magenta", m, 14.0)]) for m in every]
    signs += [(med[("session_M4", m, 14.0)] > 0 > med[("session_M3", m, 14.0)]) for m in low]
    if not all(signs):
        raise SystemExit("[!] A direction of effect changed sign: the text on Fig. 3 must be rewritten")

    # observed severities and changes
    v["DIFF_HUE"] = num((sev.hsv_hue_rule - sev.hgb_v2).abs().max())
    v["DIFF_SVM"] = num((sev.rbf_svm - sev.hgb_v2).abs().max())
    m1 = sev.xs("M1", level="session")
    v["M1C_RANGE"], v["HGB_RANGE"] = rng(m1.m1_centroid, 0), rng(m1.hgb_v2, 0)
    v["HGB_MIN"], v["HGB_MAX"] = num(m1.hgb_v2.min(), 0), num(m1.hgb_v2.max(), 0)
    o = obs[obs.method == "hgb_v2"]
    nom4 = o[(o.to != "M4") & o.exceeds_mdc95]
    if len(o) != 40 or (o.to != "M4").sum() != 24:
        raise SystemExit("[!] The number of observed changes is not 40 / 24 any more: fix the text")
    words = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    v["EX_ALL"] = str(int(o.exceeds_mdc95.sum()))
    v["EX_NOM4"] = words[len(nom4)]
    v["EX_LIST"] = "; ".join(f"{tray(r.plant)}, {r['from']}--{r.to}, {'+' if r.change_pts > 0 else ''}{num(r.change_pts)}"
                             for _, r in nom4.iterrows())
    v["EX_MARGIN"] = num((nom4.change_pts.abs() - h.mdc95).max())
    m4 = o[(o["from"] == "M1") & (o.to == "M4")]
    for k, g in (("NAC", "Nacional"), ("CCN", "CCN51")):
        v[f"{k}_M4"] = rng(m4[m4.variety == g].change_pts)
    return v


# ==========================================================================
# FIGURES
# ==========================================================================
def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    return plt


def letter(ax, s, title=""):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=9)
    if title:
        ax.set_title(title, loc="center", fontsize=8.5)


def fig1(plt, S25):
    """Photos with the neutral region outlined, and the canopy coloured by class."""
    import cv2
    S24 = S25.S24
    colour = {S24.GREEN: (46, 139, 87), S24.YELLOW: (255, 221, 0), S24.BROWN: (140, 61, 20)}
    recs = {(r["plant"], r["session"]): r for r in S24.photos()}
    fig, axes = plt.subplots(4, 4, figsize=(6.9, 5.75))
    fig.subplots_adjust(left=0.045, right=0.998, top=0.965, bottom=0.005, wspace=0.03, hspace=0.04)
    W = 900
    for i, p in enumerate(FIG1_TRAYS):
        # one crop window per tray (the same in the four sessions), 4:3, around every canopy
        data = [S24.load_capture(recs[(p, s)]) for s in SESSIONS]
        boxes = np.array([d[2]["box"] for d in data])
        H, Wf = data[0][1].shape
        y0, y1, x0, x1 = boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max()
        w = min(Wf, max(x1 - x0, (y1 - y0) * Wf / H))
        h = w * H / Wf
        cx, cy = np.clip((x0 + x1) / 2, w / 2, Wf - w / 2), np.clip((y0 + y1) / 2, h / 2, H - h / 2)
        ya, yb, xa, xb = (int(round(q)) for q in (cy - h / 2, cy + h / 2, cx - w / 2, cx + w / 2))
        for j, s in enumerate(SESSIONS):
            img, mask, col = data[j]
            size = (W, int(round(W * H / Wf)))
            small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            neutral, _ = S25.reference_masks(img, mask > 0)
            nm = cv2.resize(neutral.astype(np.uint8), size, interpolation=cv2.INTER_AREA)
            nm = cv2.morphologyEx(nm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            cont, _ = cv2.findContours(nm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cont = [c for c in cont if cv2.contourArea(c) > 400]
            cv2.drawContours(small, cont, -1, (255, 255, 255), 4)
            axes[2 * i, j].imshow(small)
            lab = mask.copy()                                  # same refinement as the training labels
            b = col["box"]
            lab[b[0]:b[1], b[2]:b[3]] = S24.AV.refine_targets(mask[b[0]:b[1], b[2]:b[3]], col)
            grey = cv2.cvtColor(cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            show = (0.35 * grey + 0.65 * 255).astype(np.uint8)
            for c, rgb in colour.items():
                show[lab[ya:yb, xa:xb] == c] = rgb
            axes[2 * i + 1, j].imshow(cv2.resize(show, size, interpolation=cv2.INTER_AREA))
            if i == 0:
                axes[0, j].set_title(s, fontsize=9)
        axes[2 * i, 0].set_ylabel(f"{tray(p).capitalize()}: photo", fontsize=8)
        axes[2 * i + 1, 0].set_ylabel(f"{tray(p).capitalize()}: classes", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.savefig(FIGS / "fig1_sessions.png", dpi=400, facecolor="white")
    plt.close(fig)


def fig2(plt, S25, t):
    caps = t["capture_colour_drift"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2), sharey=True, constrained_layout=True)
    for ax, col, lab, l in ((axes[0], "neutral_dE_vs_M1", "Colour shift of concrete floor (ΔE*ab)", "a"),
                            (axes[1], "tarp_dE_vs_M1", "Colour shift of blue tarpaulin (ΔE*ab)", "b")):
        S25._style(ax)
        for s in SESSIONS[1:]:
            q = caps[caps.session == s]
            ax.scatter(q[col], q.healthy_leaf_dE_vs_M1, s=34, marker=S25.SESSION_MARKERS[s],
                       color=S25.SESSION_COLORS[s], edgecolor="white", linewidth=0.8, label=f"{s} vs M1", zorder=3)
        ax.set_xlabel(lab)
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 18.5)
        letter(ax, l)
    axes[0].set_ylabel("Colour shift of healthy leaf (ΔE*ab)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(FIGS / "fig2_motivation.pdf")
    plt.close(fig)


def fig3(plt, S25, t):
    med = t["median_kappa"]
    panels = (("session_M2", "Towards M2"), ("session_M3", "Towards M3"), ("session_M4", "Towards M4"),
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
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in severity (points)")
    for ax in axes[1]:
        ax.set_xlabel("Colour shift of neutral reference (ΔE*ab)", fontsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    o = [l.index(NAME[m]) for m in LOW + HIGH]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(FIGS / "fig3_curves.pdf")
    plt.close(fig)


def fig4(plt, S25, t):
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
        ax.set_title(f"{tray(p).capitalize()}, {info.variety[p]}\nCd {info.cd_dose_mg_L[p]:g} mg/L", fontsize=8, loc="left")
        ax.set_xticks(x, SESSIONS)
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(-3, 75)
    for ax in axes[:, 0]:
        ax.set_ylabel("Severity (%)")
    fig.savefig(FIGS / "fig4_trajectories.pdf")
    plt.close(fig)


# ==========================================================================
# BUILD
# ==========================================================================
def render(v):
    src = (MS / "manuscript.template.tex").read_text(encoding="utf-8")
    head, body = src.split(r"\documentclass", 1)
    body = r"\documentclass" + body
    used = set(re.findall(r"@@(\w+)@@", body))
    if used - set(v):
        raise SystemExit(f"[!] no value for {sorted(used - set(v))}")
    if set(v) - used:
        print(f"[*] values not used by the template: {sorted(set(v) - used)}")
    body = re.sub(r"@@(\w+)@@", lambda m: v[m.group(1)], body)
    # a range with a minus sign inside math mode ($r=$-$0.11$) would break: values are text-safe only
    note = "%% GENERATED by docs/paper/build_manuscript.py from manuscript.template.tex: do not edit.\n"
    (MS / "manuscript.tex").write_text(note + body, encoding="utf-8", newline="\n")
    print(f"[OK] manuscript.tex ({len(used)} numbers filled in, "
          f"{len(re.findall(r'pending{', body)) - 1} [TO COMPLETE] marks left)")


def compile_pdf():
    for cmd in (["pdflatex", "-interaction=nonstopmode", "manuscript"], ["bibtex", "manuscript"],
                ["pdflatex", "-interaction=nonstopmode", "manuscript"],
                ["pdflatex", "-interaction=nonstopmode", "manuscript"]):
        r = subprocess.run(cmd, cwd=MS, capture_output=True, text=True, errors="replace", timeout=900)
    log = (MS / "manuscript.log").read_text(encoding="latin-1")
    errors = re.findall(r"^! .*", log, re.M)
    undefined = re.findall(r"(?:Citation|Reference) `[^']+' .*undefined", log)
    if r.returncode or errors or undefined:
        raise SystemExit("[!] LaTeX problems:\n" + "\n".join(errors + undefined) + f"\n    see {MS / 'manuscript.log'}")
    for ext in (".aux", ".bbl", ".blg", ".out"):
        (MS / f"manuscript{ext}").unlink(missing_ok=True)
    wide = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)]
    print(f"[OK] manuscript.pdf; overfull lines > 5 pt: {sum(w > 5 for w in wide)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    t = load()
    render(values(t))
    if not a.no_figures:
        S25 = _import(ROOT / "pipeline" / "25_drift_sensitivity_mdc.py", "s25")
        plt = setup()
        fig1(plt, S25)
        fig2(plt, S25, t)
        fig3(plt, S25, t)
        fig4(plt, S25, t)
        print(f"[OK] 4 figures in {FIGS}")
    if not a.no_pdf:
        compile_pdf()


if __name__ == "__main__":
    main()
