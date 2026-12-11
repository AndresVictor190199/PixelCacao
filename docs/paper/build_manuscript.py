"""
build_manuscript.py
===================
Builds the Plant Methods manuscript from its template:

    manuscript/manuscript.template.tex  ->  manuscript/manuscript.tex + .pdf
    photos, masks, result tables        ->  manuscript/figures/fig_*       (manuscript_figures.py)
    manuscript/figures/tikz/diag_*.tex  ->  manuscript/figures/diag_*.pdf  (pdflatex, TikZ)
    capture_colour_drift.csv            ->  manuscript/additional/Additional_file_1.csv

Every number of the text, the tables and the diagrams is read from
pipeline/outputs/rgb_drift/tables/ (scripts 24-26), so the manuscript can be
rebuilt after those scripts are re-run. `@@NAME@@` in the template or in a
diagram is replaced by values()["NAME"]; an unknown name stops the build.
manuscript.tex is generated: edit the template.

Usage:  py docs/paper/build_manuscript.py [--no-figures] [--no-pdf]
        --no-figures keeps the fig_* files and only redraws the diagrams (fast)
"""

import argparse
import importlib.util
import json
import re
import shutil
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
DATES = {"M1": "6 July", "M2": "14 July", "M3": "20 July", "M4": "4 August"}
PROBLEM = ("plant_02", "M2", "M3", "hgb_v2")                             # example of the problem diagram
DRIFT = ("plant_06", "M1", "M4", "cielab_centroid")                      # example of the drift-model diagram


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
          "drift_sensitivity", "mdc95", "observed_changes_vs_mdc", "severity_unperturbed", "drift_severity_long",
          "training_label_changes", "classifier_paired_differences", "classifier_tray_mdc95",
          "classifier_change_vs_drift")}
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
    return v | values_more(t, caps, pert, mdc, sev, words)


def example(t, plant, a, b, method):
    """(severity of photo a, the same under the measured drift a->b, kappa, Delta E, gains)."""
    p = t["drift_perturbations"]
    p = p[(p.kind == "measured_pair") & (p.plant == plant) & (p.pair_or_session == f"{a}->{b}")].iloc[0]
    q = t["drift_severity_long"]
    r = q[(q.plant == plant) & (q.session == a) & (q.method == method) & (q.perturbation_id == p.id)].iloc[0]
    return r.S - r.kappa, r.S, r.kappa, p.reference_dE, (p.gain_R, p.gain_G, p.gain_B)


def values_more(t, caps, pert, mdc, sev, words):
    """Values of the tables, the diagrams and the paired comparison of script 26."""
    v = {}
    # how far the training labels are from the rules
    lab = t["training_label_changes"]
    v["LBL_ANN"] = num(100 * lab.px_changed_by_annotator.sum() / lab.leaf_px.sum())
    v["LBL_CHR"] = num(100 * lab.px_changed_by_chroma_rule.sum() / lab.leaf_px.sum())
    v["LBL_NONE"] = words[int((lab.px_changed_by_annotator == 0).sum())]
    v["LBL_MAX"] = num((100 * lab.px_changed_by_annotator / lab.leaf_px).max())
    v["LBL_DSEV"] = num((lab.severity_annotator - lab.severity_hue_rule).abs().max())
    r = lab[(lab.plant == "plant_02") & (lab.session == "M4")].iloc[0]              # photo of the label figure
    v["LBL_EX_ANN"], v["LBL_EX_CHR"] = (num(100 * r[f"px_changed_by_{k}"] / r.leaf_px) for k in ("annotator", "chroma_rule"))

    # acquisition and floor, by session
    rows, floor = [], []
    for s in SESSIONS:
        q = caps[caps.session == s]
        iso, ev = sorted({int(x) for x in q.iso}), sorted({float(x) for x in q.exposure_bias_ev})
        sign = lambda x: ("+" if x > 0 else "") + num(x) if x else "0"
        rows.append(f"{s} & {DATES[s]} & {'/'.join(sorted(set(q.light_source))).capitalize()} & "
                    f"{' or '.join(map(str, iso))} & f/{num(q.f_number.min())}--f/{num(q.f_number.max())} & "
                    f"{', '.join(sign(x) for x in ev)}" + r"\\")
        shift = (lambda c: "reference" if s == "M1" else f"{num(q[c].mean())} ({rng(q[c])})")
        floor.append(f"{s} & {rng(q.neutral_R_over_G, 2)} & {rng(q.neutral_B_over_G, 2)} & "
                     f"{shift('neutral_dE_vs_M1')} & {shift('healthy_leaf_dE_vs_M1')}" + r"\\")
    v["TABLE_SESSIONS"], v["TABLE_FLOOR"] = "\n".join(rows), "\n".join(floor)

    # examples drawn in the diagrams
    p, a, b, m = PROBLEM
    s0, _, k, de, _ = example(t, p, a, b, m)
    v["EX_SA"], v["EX_SB"], v["EX_DS"] = num(s0), num(sev.loc[(p, b), m]), num(sev.loc[(p, b), m] - sev.loc[(p, a), m])
    v["EX_KAPPA"], v["EX_DE"] = num(k), num(de)
    p, a, b, m = DRIFT
    s0, s1, k, de, g = example(t, p, a, b, m)
    v["DR_S0"], v["DR_S1"], v["DR_K"], v["DR_DE"] = num(s0, 2), num(s1, 2), num(k, 2), num(de)
    v["DR_G"] = ",\\,".join(num(x, 2) for x in g)
    ks = [example(t, p, a, b, m)[2] for m in LOW], [example(t, p, a, b, m)[2] for m in HIGH]
    v["DR_LOW"], v["DR_HIGH"] = rng(ks[0]), rng(ks[1])

    # paired comparison (script 26)
    d = t["classifier_paired_differences"]
    first, centroid = d[d.groups == "within first group"], d[d.groups == "within centroid group"]
    between = d[d.groups == "between groups"]
    if not ((first.mdc95_diff_ci_low > 0).all() and (between.mdc95_diff_ci_low > 0).all()
            and (centroid.mdc95_diff_ci_low <= 0).all() and between.mdc95_trays_higher.min() >= 7):
        raise SystemExit("[!] A paired difference changed side: the text on the paired comparison must be rewritten")
    order = list(dict.fromkeys(t["classifier_tray_mdc95"].method))
    if order[:4] != ["gaussian_mixture", "rbf_svm", "hgb_v2", "hsv_hue_rule"]:
        raise SystemExit("[!] The order of the first group changed: rewrite the text")
    v["PD_FIRST"], v["PD_BETWEEN"], v["PD_CENTROID"] = rng(first.mdc95_diff), rng(between.mdc95_diff), rng(centroid.mdc95_diff)
    v["TABLE_PAIRED"] = "\n".join(
        f"{NAME[r.method_b]} $-$ {NAME[r.method_a]} & {num(r.beta_diff, 3)} [{num(r.beta_diff_ci_low, 3)}, "
        f"{num(r.beta_diff_ci_high, 3)}] & {r.beta_trays_higher} & {num(r.mdc95_diff, 2)} [{num(r.mdc95_diff_ci_low, 2)}, "
        f"{num(r.mdc95_diff_ci_high, 2)}] & {r.mdc95_trays_higher}" + r"\\" for r in first.itertuples())
    c = t["classifier_change_vs_drift"].set_index("method")
    v["TABLE_CHANGE"] = "\n".join(
        f"{NAME[m]} & {num(r.mdc95)} & {num(r.severity_M1_median)} & {num(r.change_M1_M4_median_Nacional)} & "
        f"{num(r.change_over_mdc95_Nacional)} & {num(r.change_M1_M4_median_CCN51)} & {num(r.change_over_mdc95_CCN51)} & "
        f"{int(r.exceed_without_M4)} & {int(r.exceed_with_M4)}" + r"\\" for m, r in c.iterrows())
    if (c.n_without_M4 != 24).any() or (c.n_with_M4 != 16).any():
        raise SystemExit("[!] Table of observed changes: 24 + 16 expected")
    v["RATIO_LOW"], v["RATIO_HIGH"] = (rng(c.loc[list(g)].change_over_mdc95_Nacional, 0) for g in (LOW, HIGH))
    v["RATIO_CCN"] = rng(c.change_over_mdc95_CCN51)
    return v


# ==========================================================================
# BUILD
# ==========================================================================
ADDITIONAL_1 = (  # (column of capture_colour_drift.csv, column of the additional file)
    ("tray", "tray"), ("variety", "variety"), ("cd_dose_mg_L", "cd_mg_per_L"), ("session", "session"),
    ("visit", "date"), ("photo", "photo"), ("white_balance", "white_balance"),
    ("light_source", "light_source_estimated_by_camera"), ("iso", "iso"), ("exposure_time_s", "exposure_time_s"),
    ("exposure_bias_ev", "exposure_compensation_ev"), ("f_number", "f_number"),
    ("neutral_px_pct_of_frame", "floor_pct_of_frame"), ("neutral_L", "floor_L"), ("neutral_a", "floor_a"),
    ("neutral_b", "floor_b"), ("neutral_R_over_G", "floor_linear_R_over_G"),
    ("neutral_B_over_G", "floor_linear_B_over_G"), ("tarp_L", "tarpaulin_L"), ("tarp_a", "tarpaulin_a"),
    ("tarp_b", "tarpaulin_b"), ("healthy_leaf_L", "healthy_leaf_L"), ("healthy_leaf_a", "healthy_leaf_a"),
    ("healthy_leaf_b", "healthy_leaf_b"), ("neutral_dE_vs_M1", "floor_dE_from_M1"),
    ("tarp_dE_vs_M1", "tarpaulin_dE_from_M1"), ("healthy_leaf_dE_vs_M1", "healthy_leaf_dE_from_M1"))


def additional_files(t):
    """Additional file 1: camera settings (EXIF) and measured reference colours of the 32 photographs."""
    c = t["capture_colour_drift"].copy()
    c["tray"] = c.plant.str[-2:].astype(int)
    c["variety"] = c.variety.replace({"CCN51": "CCN 51"})
    out = c[[a for a, _ in ADDITIONAL_1]].rename(columns=dict(ADDITIONAL_1)).sort_values(["tray", "session"])
    (MS / "additional").mkdir(exist_ok=True)
    out.to_csv(MS / "additional" / "Additional_file_1.csv", index=False, lineterminator="\n")
    print(f"[OK] Additional file 1 ({len(out)} photographs)")


def diagrams(v):
    """Fills and compiles the TikZ diagrams; returns the names of the values they use."""
    used, work = set(), FIGS / "tikz_build"                               # sibling of assets/, as the sources expect
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    for src in sorted((FIGS / "tikz").glob("*.tex")):
        text = src.read_text(encoding="utf-8")
        names = set(re.findall(r"@@(\w+)@@", text))
        if names - set(v):
            raise SystemExit(f"[!] {src.name}: no value for {sorted(names - set(v))}")
        used |= names
        math_safe = {k: str(v[k]).replace("$-$", "-") for k in names}      # the diagrams use them in math mode
        (work / src.name).write_text(re.sub(r"@@(\w+)@@", lambda m: math_safe[m.group(1)], text), encoding="utf-8")
    for src in sorted(work.glob("diag_*.tex")):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", src.name], cwd=work, capture_output=True, text=True,
                           errors="replace", timeout=600)
        errors = re.findall(r"^! .*(?:\n.*){0,3}", r.stdout, re.M)
        if r.returncode or errors:
            raise SystemExit(f"[!] {src.name}:\n" + "\n".join(errors))
        shutil.move(work / f"{src.stem}.pdf", FIGS / f"{src.stem}.pdf")
    print(f"[OK] {len(list(work.glob('diag_*.tex')))} diagrams")
    shutil.rmtree(work)
    return used


def render(v, elsewhere=frozenset()):
    src = (MS / "manuscript.template.tex").read_text(encoding="utf-8")
    head, body = src.split(r"\documentclass", 1)
    body = r"\documentclass" + body
    used = set(re.findall(r"@@(\w+)@@", body))
    if used - set(v):
        raise SystemExit(f"[!] no value for {sorted(used - set(v))}")
    if set(v) - used - elsewhere:
        print(f"[*] values not used: {sorted(set(v) - used - elsewhere)}")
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
    v = values(t)
    facts = FIGS / "assets" / "figure_values.json"
    if not a.no_figures:
        _import(HERE / "manuscript_figures.py", "manuscript_figures").make_all(t)
        print(f"[OK] figures in {FIGS}")
    elif not facts.exists():
        raise SystemExit("[!] No figures yet: run once without --no-figures")
    v |= json.loads(facts.read_text(encoding="utf-8"))
    additional_files(t)
    render(v, diagrams(v))
    if not a.no_pdf:
        compile_pdf()


if __name__ == "__main__":
    main()
