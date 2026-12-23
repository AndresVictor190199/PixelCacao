"""
build_manuscript.py
===================
Builds the Plant Methods manuscript from its template:

    manuscript/manuscript.template.tex  ->  manuscript/manuscript.tex + .pdf
    photos, masks, result tables        ->  manuscript/figures/fig_*       (manuscript_figures.py)
    manuscript/figures/tikz/diag_*.tex  ->  manuscript/figures/diag_*.pdf  (pdflatex, TikZ)
    capture_colour_drift.csv + image_quality.csv ->  manuscript/additional/Additional_file_1.csv
    sensitivity checks (script 28)               ->  manuscript/additional/Additional_file_2.zip
    decision_rule_*.csv (script 30)              ->  manuscript/additional/Additional_file_3.zip

Computed results for the text, tables and diagrams are read from
pipeline/outputs/rgb_drift/tables/ (scripts 24-31), so the manuscript can be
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
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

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
CHECKS = ("rgb_exclusions", "rgb_group_gaps", "reference_regions", "reference_transfer",
          "reference_transfer_summary")
RULES = ("decision_rule_definitions", "decision_rule_drift", "decision_rule_contrasts")   # script 30
FLOOR = ("floor_strips", "floor_texture_matches", "floor_same_place", "floor_strip_q95")                 # script 31
PRIOR_EXP = 0.7                                                          # attenuation of the class prior (script 24)

LOW = ("hsv_hue_rule", "gaussian_mixture", "rbf_svm", "hgb_v2")          # first group
HIGH = ("ycbcr_centroid", "cielab_centroid", "m1_centroid")              # centroid group
NAME = {"hsv_hue_rule": "Hue rule", "cielab_centroid": "CIELAB centroid", "ycbcr_centroid": "CbCr centroid",
        "gaussian_mixture": "Gaussian mixture", "rbf_svm": "RBF SVM", "hgb_v2": "HGB",
        "m1_centroid": "M1-referenced centroid"}
SESSIONS = ("M1", "M2", "M3", "M4")
DATES = {"M1": "July 6", "M2": "July 14", "M3": "July 20", "M4": "August 4"}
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
          "classifier_change_vs_drift", "image_quality", *CHECKS, *RULES, *FLOOR)}
    ctrl = t["drift_severity_long"].query("kind == 'controlled'").copy()
    ctrl["x"] = ctrl["sign"] * ctrl["delta"]
    t["median_kappa"] = ctrl.groupby(["direction", "method", "x"])["kappa"].median()
    return t


def check_values(t):
    gaps = t["rgb_group_gaps"].query("scope == 'both'")
    sessions = gaps.query("factor == 'session'")
    trays = gaps.query("factor == 'plant'")
    if len(sessions) != 4 or len(trays) != 8 or gaps.gap_pp.min() <= 0:
        raise ValueError("Review the group separation and exclusion summaries before rebuilding")
    other = gaps.query("factor == 'comparison'").set_index("value")
    m4 = t["rgb_group_gaps"].query("factor == 'session' and value == 'M4'").set_index("scope")
    for scope, expected in (("recipients", (24, 96)), ("gains", (32, 48)), ("both", (24, 48))):
        if tuple(m4.loc[scope, ["photos", "gains"]]) != expected:
            raise ValueError(f"Check M4 omission sizes for {scope}")
    summary = t["reference_transfer_summary"]
    main = summary.query("pairs == 'from_M1' and target == 'healthy_leaf' and metric == 'dE'").set_index("source")
    floor = main.loc["floor"]
    halves = main.loc[["left", "right", "top", "bottom"]]
    counts = summary.query("source == 'floor'").set_index(["target", "pairs", "metric"]).improved
    return dict(SESSION_GAP=rng(sessions.gap_pp, 2), TRAY_GAP=rng(trays.gap_pp, 2),
                M4_IMAGES_ONLY=num(m4.loc["recipients", "hgb_q95_pp"], 3),
                M4_GAINS_ONLY=num(m4.loc["gains", "hgb_q95_pp"], 3),
                M4_BOTH=num(m4.loc["both", "hgb_q95_pp"], 3),
                SESSION_HGB=rng(sessions.hgb_q95_pp, 2), TRAY_HGB=rng(trays.hgb_q95_pp, 2),
                ALIGNED_HGB=num(other.loc["aligned_forward", "hgb_q95_pp"], 2),
                UNTRAINED_GAP=num(other.loc["trays_5_to_8", "gap_pp"], 2),
                TRANSFER_BEFORE=num(floor.initial_median, 2), TRANSFER_AFTER=num(floor.residual_median, 2),
                TRANSFER_N=num(floor.improved, 0), TRANSFER_TRAYS=num(floor.trays_positive_median, 0),
                LIGHT_N=str(counts["healthy_leaf", "from_M1", "L"]),
                CHROMA_N=str(counts["healthy_leaf", "from_M1", "ab"]),
                ALL_LEAF_N=str(counts["leaf", "from_M1", "dE"]),
                FORWARD_N=str(counts["healthy_leaf", "all_forward", "dE"]),
                HALF_COUNT=rng(halves.improved, 0), HALF_ERROR=rng(halves.residual_median, 2),
                COMMON_N=str(main.loc["common_only", "improved"]), OTHER_N=str(main.loc["other_trays", "improved"]),
                TARP_N=str(main.loc["tarp", "improved"]))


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
    qc = t["image_quality"]
    for j, x in qc.groupby("session"):
        v[f"TEXTURE_{j}"] = num(x.laplacian_variance.median(), 0)
        v[f"AREA_{j}"] = num(x.n_leaf_px.mean() / 1e6, 2)
    v["BLUR_MED"] = num(qc.blur_change_pp.abs().median(), 2)
    v["BLUR_MAX"] = num(qc.blur_change_pp.abs().max(), 2)
    v["ZERO_MAX"] = num(qc.leaf_any_zero_pct.max(), 2)
    v["SAT_MAX"] = num(qc.leaf_any_255_pct.max(), 3)
    # Signed differences of archived CIELAB coordinates (two decimal places).
    first = caps[caps.session == "M1"].set_index("plant")
    later = caps[caps.session != "M1"].set_index("plant")
    for channel in ("L", "a", "b"):
        def delta(prefix):
            key = f"{prefix}_{channel}"
            return later[key] - first[key].reindex(later.index)
        floor, green = delta("neutral"), delta("healthy_leaf")
        early = later.session != "M4"
        v[f"SIGNED_{channel}_EARLY"] = num(floor[early].corr(green[early]), 3)
        v[f"SIGNED_{channel}_ALL"] = num(floor.corr(green), 3)
    d = t["classifier_definitions"]
    get = lambda m, p: d[(d.method == m) & d.parameter.str.startswith(p)]["value"].iloc[0]
    for k, c in (("H", "healthy"), ("C", "chlorotic"), ("N", "necrotic")):
        for tag, m in (("LAB", "cielab_centroid"), ("CC", "ycbcr_centroid")):
            v[f"{tag}_{k}"] = ", ".join(num(x) for x in get(m, f"centroid {c}").split(","))
    sample = [int(x) for x in re.search(r"shared capped draw = \[(.*?)\]", get("cielab_centroid", "training labels")).group(1).split(",")]
    v["N_SAMPLE"] = f"{sum(sample):,}".replace(",", r"\,")

    # measured drift
    for s in ("M2", "M3", "M4"):
        v[f"NEU_{s}"] = num(caps[caps.session == s].neutral_dE_vs_M1.mean())
    if caps.groupby("session").neutral_dE_vs_M1.mean().idxmax() != "M4":
        raise SystemExit("[!] M4 no longer has the largest mean floor shift: rewrite the omission analyses in the Methods")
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
    v["SLOPE10_LOW"], v["SLOPE10_HIGH"] = rng(10 * sens.loc[low].beta_chromatic), rng(10 * sens.loc[high].beta_chromatic)
    v["MDC_MIN"], v["MDC_MAX"] = num(mdc.mdc95.min()), num(mdc.mdc95.max())
    # largest simulated change against the observed M1-to-M4 rises: the Results state on which side each variety lies
    top = t["drift_severity_long"].query("kind == 'measured_pair' and method == 'hgb_v2'").kappa.abs().max()
    rise = obs[(obs.method == "hgb_v2") & (obs["from"] == "M1") & (obs["to"] == "M4")].set_index("variety").change_pts
    if rise["Nacional"].min() <= top or rise["CCN51"].max() >= top:
        raise SystemExit("[!] The M1-to-M4 rises are no longer split by the largest simulated change: rewrite the Results")
    v["MAX_HGB"] = num(top)
    h = mdc.loc["hgb_v2"]
    v["MDC_HGB"], v["MDC_HGB_CI"] = num(h.mdc95, 3), ci(h.mdc95_ci_low, h.mdc95_ci_high)
    v["WB_LOW"], v["EXP_LOW"] = rng(mdc.loc[low].mdc95_chromatic_only), rng(mdc.loc[low].mdc95_exposure_only)
    for k, m in (("LAB", "cielab_centroid"), ("M1", "m1_centroid"), ("CC", "ycbcr_centroid")):
        v[f"EXPO_{k}"], v[f"WBO_{k}"] = num(mdc.loc[m].mdc95_exposure_only), num(mdc.loc[m].mdc95_chromatic_only)
    v["TARP_MDC"] = rng(mdc.mdc95_tarp_upper_bound)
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
    v["EX_MARGIN"] = num((nom4.change_pts.abs() - h.mdc95).max())
    early_ids = pert.loc[(pert.kind == "measured_pair")
                         & ~pert.pair_or_session.fillna("").str.contains("M4"), "id"]
    simulations = t["drift_severity_long"]
    early = simulations.loc[(simulations.method == "hgb_v2") & (simulations.session != "M4")
                            & simulations.perturbation_id.isin(early_ids), "kappa"].abs()
    early_q = early.quantile(0.95)
    v["EARLY_Q"] = num(early_q, 2)
    v["EARLY_COUNT"] = str(int((o.loc[o.to != "M4", "change_pts"].abs() > early_q).sum()))
    m4 = o[(o["from"] == "M1") & (o.to == "M4")]
    for k, g in (("NAC", "Nacional"), ("CCN", "CCN51")):
        v[f"{k}_M4"] = rng(m4[m4.variety == g].change_pts)
    return v | values_more(t, caps, pert, mdc, sev, words) | check_values(t) | values_rules(t, mdc) | values_floor(t) | values_points()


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
    v["LBL_ANN"] = num(100 * lab.px_reconstructed_vs_saved.sum() / lab.leaf_px.sum(), 2)
    v["LBL_CHR"] = num(100 * lab.px_changed_by_chroma_rule.sum() / lab.leaf_px.sum())
    v["LBL_NONE"] = words[int((lab.px_reconstructed_vs_saved == 0).sum())]
    v["LBL_MAX"] = num((100 * lab.px_reconstructed_vs_saved / lab.leaf_px).max())
    r = lab[(lab.plant == "plant_02") & (lab.session == "M4")].iloc[0]              # photo of the label figure
    v["LBL_EX_ANN"], v["LBL_EX_CHR"] = (num(100 * r[k] / r.leaf_px) for k in ("px_reconstructed_vs_saved", "px_changed_by_chroma_rule"))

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
    v["RATIO_CCN"] = rng(c.loc[list(LOW)].change_over_mdc95_CCN51)
    return v


ACC_COLUMNS = ("iou_healthy", "iou_chlorotic", "iou_necrotic", "f1_damaged")


def values_points(table=None):
    """Cells of the accuracy table (pooled rows of point_accuracy.csv, written by script 29).

    Script 29 scores only after the four rating returns are verified, so until then the file is
    absent and every cell stays a red dash. The times of the main passes hold no answer and come
    from point_rating_times.csv, written once the three main returns are verified.
    """
    path = T / "point_accuracy.csv" if table is None else Path(table)
    scored = pd.read_csv(path).query("image == 'pooled'").set_index("method") if path.exists() else None
    times = pd.read_csv(T / "point_rating_times.csv")
    minutes = [num(x) for x in sorted(times.active_min)]
    out = {"RATE_MIN": f"{minutes[0]}, {minutes[1]} and {minutes[2]}", "RATE_S": rng(times.median_s_per_point)}
    for method in LOW + HIGH:
        for column in ACC_COLUMNS:
            x = np.nan if scored is None or method not in scored.index else scored.loc[method, column]
            out[f"ACC_{method}_{column}"] = r"\missing" if pd.isna(x) else num(x, 2)
    return out


def values_floor(t):
    """Place of the floor region (script 31)."""
    strips, tex, place = t["floor_strips"], t["floor_texture_matches"], t["floor_same_place"]
    q = t["floor_strip_q95"].pivot(index="method", columns="strip", values="q95")
    ref = t["floor_strip_q95"].drop_duplicates("method").set_index("method")["q95_script25"]
    upper = strips.region_in_upper_third_pct > 50
    same = tex[tex.comparison == "same session, next tray"].groupby(["plant_a", "session_a"])
    other = tex[tex.comparison == "same tray, other session"].groupby(["plant_a", "session_a", "session_b"])
    if set(strips.session[~upper]) != {"M1"} or not same.same_floor.all().all() or other.same_floor.any().any():
        raise SystemExit("[!] The floor regions of script 31 changed: fix the text")
    return {"FLOOR_UPPER": str(int(upper.sum())), "FLOOR_LOWER": str(int((~upper).sum())),
            "FLOOR_SAME_N": str(same.ngroups), "FLOOR_SAME_MIN": str(int(tex.consistent[tex.same_floor].min())),
            "FLOOR_OTHER_N": str(other.ngroups),
            "FLOOR_STRIPS": num(strips.strips_dE.median()), "FLOOR_STRIPS_MAX": num(strips.strips_dE.max()),
            "FLOOR_PLACE": num(place.upper_dE.median()), "FLOOR_PLACE_MAX": num(place.upper_dE.max()),
            "FLOOR_Q_DIFF": num(q.sub(ref, axis=0).abs().max().max()),
            **{f"FLOOR_GAP_{s.upper()}": num(q.loc[list(HIGH), s].min() - q.loc[list(LOW), s].max()) for s in ("upper", "lower")}}


def check_masks():
    """The text describes 16 masks labelled by hand and 16 corrected ones: warn while the files say otherwise."""
    m = pd.read_csv(ROOT / "hsv_hgb_v2_classifier" / "outputs" / "metrics_summary.csv")
    n = int(m.origin.str.startswith("corrected").sum())
    if n != len(m):
        print(f"[!] The text describes the final run (32 masks labelled or corrected by hand); the files hold {n}")


def values_rules(t, mdc):
    """Values of the decomposition of the decision rules (script 30). Every claim of the text is checked."""
    v, d = {}, t["decision_rule_drift"].set_index("rule")
    if not (d.index.is_unique and len(d.query("family == 'factorial'")) == 16):
        raise SystemExit("[!] decision_rule_drift.csv: 16 unique factorial rules expected")
    c = t["decision_rule_contrasts"]
    step = lambda factor, cell: c[(c.factor == factor) & (c.cell == cell)].iloc[0]
    grid = set(d.index[d.family == "factorial"])
    cells = lambda factor: c[(c.factor == factor) & c.rule_a.isin(grid) & c.rule_b.isin(grid)]   # the factorial cells
    pos = lambda x, k=1: num(abs(x), k)                                  # a reduction, written as a positive number
    down = lambda r, k=1: ci(abs(r.q95_diff_ci_high), abs(r.q95_diff_ci_low), k)
    up = lambda r, k=1: ci(r.q95_diff_ci_low, r.q95_diff_ci_high, k)
    q = lambda rule, k=1: num(d.loc[rule, "q95"], k)
    qci = lambda rule, k=1: ci(d.loc[rule, "q95_ci_low"], d.loc[rule, "q95_ci_high"], k)

    for rule, published in (("lab_centroid_flat", "cielab_centroid"), ("lab_gmm_prior", "gaussian_mixture"),
                            ("m1_centroid_flat", "m1_centroid")):
        if abs(d.loc[rule, "q95"] - mdc.loc[published, "mdc95"]) > 5e-3:
            raise SystemExit(f"[!] {rule} no longer reproduces {published}: re-run script 30")
    prior, lda = step("prior", "mean of 8 factorial cells"), step("class model centroid -> lda", "mean of 4 factorial cells")
    qda, gmm = step("class model lda -> qda", "mean of 4 factorial cells"), step("class model qda -> gmm", "mean of 4 factorial cells")
    light = step("lightness L* added", "mean of 8 factorial cells")
    m1 = step("M1 rule centroid -> QDA", "M1-referenced, equal priors")
    nb = step("prior", "naive Bayes HSV")
    factorial = d[d.family == "factorial"].sort_values("q95")
    distinct = d[(d.family != "check") & ~d.index.isin(d.same_as_published.dropna())]
    rho = distinct.severity_M1_median.rank().corr(distinct.q95.rank())
    checks = c[c.factor == "check"].set_index("cell").q95_diff
    claims = {
        "the prior lowers Q95 in every cell and every tray": (cells("prior").q95_diff_ci_high < 0).all()
                                                             and prior.q95_trays_b_higher == 0,
        "a shared covariance lowers Q95 in every cell": (cells("class model centroid -> lda").q95_diff < 0).all()
                                                       and lda.q95_diff_ci_high < 0 and lda.q95_trays_b_higher == 0,
        "class covariances and mixtures raise Q95 slightly": qda.q95_diff_ci_low > 0 and gmm.q95_diff_ci_low > 0,
        "L* raises Q95 through the common gains": light.q95_diff_ci_low > 0 and light.q95_trays_b_higher == 8
                                                  and light.beta_exposure_diff_ci_low > 0
                                                  and light.beta_diff_ci_low < 0 < light.beta_diff_ci_high,
        "the M1 rule with class covariances halves Q95": m1.q95_diff_ci_high < 0
                                                         and d.loc["m1_qda_flat", "q95"] < 0.5 * d.loc["m1_centroid_flat", "q95"],
        "the prior lowers naive Bayes": nb.q95_diff_ci_high < 0,
        "LDA with the prior has the lowest Q95": list(factorial.index[:2]) == ["ab_lda_prior", "lab_lda_prior"],
        "their CIs overlap that of the Gaussian mixture": (d.loc[["ab_lda_prior", "lab_lda_prior"], "q95_ci_high"]
                                                           > d.loc["gaussian_mixture", "q95_ci_low"]).all(),
        "the one-class rule depends on alpha": d.loc["one_class_a05", "q95"] > d.loc["one_class_a01", "q95"],
        "rules with higher M1 severity respond more": rho > 0.5,
        "the three checks change Q95 by less than 0.5 points": checks.abs().max() < 0.5,
    }
    if not all(claims.values()):
        raise SystemExit(f"[!] The decision-rule text must be rewritten: {[k for k, ok in claims.items() if not ok]}")

    share = t["decision_rule_definitions"].query("rule == '(all prior)'").set_index("parameter").value
    for k, cls in (("H", "healthy"), ("N", "necrotic"), ("C", "chlorotic")):
        v[f"RS_SHARE_{k}"] = num(100 * np.exp(float(share[f"log prior {cls}"]) / PRIOR_EXP), 0)
    spread = t["decision_rule_definitions"].query("rule == 'ab_lda_*'")["value"].iloc[0].split(",")
    v["RS_SD_A"], v["RS_SD_B"] = num(float(spread[0]) ** 0.5), num(float(spread[3]) ** 0.5)
    v["RS_PRIOR"], v["RS_PRIOR_CI"] = pos(prior.q95_diff), down(prior)
    v["RS_PRIOR_RANGE"] = rng(cells("prior").q95_diff.abs())
    v["RS_LDA"], v["RS_LDA_CI"] = pos(lda.q95_diff), down(lda)
    v["RS_LDA_QDA"], v["RS_QDA_GMM"] = num(qda.q95_diff, 2), num(gmm.q95_diff, 2)
    v["RS_L"], v["RS_L_CI"] = num(light.q95_diff), up(light)
    v["RS_L_CEN"] = num(step("lightness L* added", "nearest centroid, equal priors").q95_diff)
    v["RS_L_BETA_CI"] = ci(light.beta_diff_ci_low, light.beta_diff_ci_high, 3)
    rules = dict(LAB_FLAT="lab_centroid_flat", LAB_PRIOR="lab_centroid_prior", LAB_LDA="lab_lda_prior",
                 AB_LDA="ab_lda_prior", GMM="gaussian_mixture", HGB="hgb_v2", M1_FLAT="m1_centroid_flat",
                 M1_QDA="m1_qda_flat", M1_QDA_PRIOR="m1_qda_prior", NB_FLAT="nb_hsv_flat", NB_PRIOR="nb_hsv_prior",
                 OC1="one_class_a01", OC5="one_class_a05")
    for k in ("LAB_FLAT", "LAB_PRIOR", "LAB_LDA", "AB_LDA", "GMM", "M1_QDA", "M1_QDA_PRIOR", "NB_FLAT", "NB_PRIOR",
              "OC1", "OC5"):
        v[f"RS_Q_{k}"] = q(rules[k])
    for k in ("AB_LDA", "LAB_LDA", "GMM"):
        v[f"RS_CI_{k}"] = qci(rules[k])
    for k in ("LAB_FLAT", "M1_FLAT", "HGB"):
        v[f"RS_S_{k}"] = num(d.loc[rules[k], "severity_M1_median"])
    v["RS_M1"], v["RS_M1_CI"] = pos(m1.q95_diff), down(m1)
    v["RS_N_RULES"], v["RS_RHO"] = str(len(distinct)), num(rho, 2)
    v["RS_LOW_SEV"] = rng(factorial.severity_M1_median.iloc[:4])
    v["RS_CHECK_MAX"] = num(checks.abs().max(), 2)
    v["RS_CHK_HUE"], v["RS_CHK_GMM5"], v["RS_CHK_SVM"] = (
        num(checks[k], 2) for k in ("circular hue", "5 mixture components", "1000 Nystroem components"))

    rows = (("Class prior added (mean of 8)", prior), ("Shared covariance instead of centroid (mean of 4)", lda),
            ("Class covariances instead of shared (mean of 4)", qda), ("Mixture instead of class covariance (mean of 4)", gmm),
            ("$L^*$ added (mean of 8)", light), ("M1-referenced: class covariances instead of centroid", m1))
    v["TABLE_RULE_STEPS"] = "\n".join(
        f"{label} & {num(r.beta_diff, 3)} [{num(r.beta_diff_ci_low, 3)}, {num(r.beta_diff_ci_high, 3)}] & "
        f"{num(r.beta_exposure_diff, 3)} [{num(r.beta_exposure_diff_ci_low, 3)}, {num(r.beta_exposure_diff_ci_high, 3)}] & "
        f"{num(r.q95_diff, 2)} [{num(r.q95_diff_ci_low, 2)}, {num(r.q95_diff_ci_high, 2)}] & {int(r.q95_trays_b_higher)}"
        + r"\\" for label, r in rows)
    return v


# ==========================================================================
# BUILD
# ==========================================================================
ADDITIONAL_1 = (  # (column of capture_colour_drift.csv, column of the additional file)
    ("tray", "tray"), ("variety", "variety"), ("cd_dose_mg_L", "nominal_cd_mg_per_L"), ("session", "session"),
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
    keys = ["plant", "session", "photo", "n_leaf_px"]
    c = t["capture_colour_drift"].merge(t["image_quality"], on=keys, how="outer",
                                         validate="one_to_one", indicator=True)
    if len(c) != 32 or not c["_merge"].eq("both").all() or c.duplicated(["plant", "session"]).any():
        raise ValueError("Image diagnostics must match all 32 captures and mask sizes")
    c["tray"] = c.plant.str[-2:].astype(int)
    c["variety"] = c.variety.replace({"CCN51": "CCN 51"})
    out = c[[a for a, _ in ADDITIONAL_1]].rename(columns=dict(ADDITIONAL_1)).sort_values(["tray", "session"])
    (MS / "additional").mkdir(exist_ok=True)
    for key in ["n_leaf_px", *[col for col in t["image_quality"] if col not in keys]]:
        out[key] = c[key].round(6)
    out.to_csv(MS / "additional" / "Additional_file_1.csv", index=False, lineterminator="\n")
    print(f"[OK] Additional file 1 ({len(out)} photographs)")
    for k, names in ((2, CHECKS), (3, RULES)):       # 2: sensitivity checks (script 28); 3: decision rules (script 30)
        archive = MS / "additional" / f"Additional_file_{k}.zip"
        with ZipFile(archive.with_suffix(".tmp"), "w") as z:
            for name in names:
                path = T / f"{name}.csv"
                z.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
        archive.with_suffix(".tmp").replace(archive)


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
    print(f"[OK] manuscript.tex ({len(used)} values filled in, "
          f"{len(re.findall(r'pending{', body)) - 1} author notes left)")


def compile_pdf():
    for cmd in (["pdflatex", "-interaction=nonstopmode", "manuscript"], ["bibtex", "manuscript"],
                ["pdflatex", "-interaction=nonstopmode", "manuscript"],
                ["pdflatex", "-interaction=nonstopmode", "manuscript"]):
        r = subprocess.run(cmd, cwd=MS, capture_output=True, text=True, errors="replace", timeout=900)
        if r.returncode:
            raise SystemExit(f"[!] {cmd[0]} failed\n{r.stdout[-1800:]}\n{r.stderr[-500:]}")
    logfile = MS / "manuscript.log"
    log = logfile.read_text(encoding="latin-1")
    for _ in range(3):
        if "Rerun to get cross-references right" not in log:
            break
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "manuscript"], cwd=MS,
                       capture_output=True, check=True, timeout=900)
        log = logfile.read_text(encoding="latin-1")
    if "Rerun to get cross-references right" in log:
        raise SystemExit("[!] Cross-references did not stabilise")
    errors = re.findall(r"^! .*", log, re.M)
    undefined = re.findall(r"(?:Citation|Reference) `[^']+' .*undefined", log)
    if errors or undefined:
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
    check_masks()
    render(v, diagrams(v))
    if not a.no_pdf:
        compile_pdf()


if __name__ == "__main__":
    main()
