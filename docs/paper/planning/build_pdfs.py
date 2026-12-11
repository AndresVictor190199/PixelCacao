"""
build_pdfs.py
=============
Builds the Plant Methods planning PDFs (revision 2) and the annotator guide
from the HTML templates in this folder:

    plan_rev2.template.html          -> plan_rev2.pdf          paper plan and manuscript structure
    work_summary_rev2.template.html  -> work_summary_rev2.pdf  work summary for co-authors
    annotator_guide.template.html    -> annotator_guide.pdf    grid-point labelling guide

Every number taken from the analysis is read from the result tables (so the
PDFs can be rebuilt after script 25 is re-run, e.g. with the bench-test
gains): `{{name}}` placeholders are filled from pipeline/outputs/rgb_drift/
and hsv_hgb_v2_classifier/outputs/. The timeline is drawn here (`{{GANTT}}`).
The HTML is printed by headless Microsoft Edge (or Chrome).

Usage:  py docs/paper/planning/build_pdfs.py
"""

import csv
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import paths  # noqa: E402

T = paths.rgb_drift("tables")
DOCUMENTS = ("plan_rev2", "work_summary_rev2", "annotator_guide")
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
TODAY = dt.date(2026, 12, 9)


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def f1(x):
    return f"{float(x):.1f}"


def f2(x):
    return f"{float(x):.2f}"


# ==========================================================================
# NUMBERS
# ==========================================================================
def values():
    v = {}
    label = {r["method"]: r["label"] for r in read(T / "drift_sensitivity.csv")}
    sens = sorted(read(T / "drift_sensitivity.csv"), key=lambda r: float(r["beta_chromatic"]))
    mdc = {r["method"]: r for r in read(T / "mdc95.csv")}
    obs = read(T / "observed_changes_vs_mdc.csv")
    rows = []
    for r in sens:
        m = r["method"]
        n_ex = sum(o["exceeds_mdc95"] == "True" for o in obs if o["method"] == m)
        n_all = sum(o["method"] == m for o in obs)
        md = mdc[m]
        rows.append(f"<tr><td class='num'>{r['rank_most_robust_first']}</td><td>{label[m]}</td>"
                    f"<td class='num'>{f2(r['beta_chromatic'])} [{f2(r['beta_ci_low'])}, {f2(r['beta_ci_high'])}]</td>"
                    f"<td class='num'>{f2(r['beta_exposure'])}</td>"
                    f"<td class='num'>{f1(md['mdc95'])} [{f1(md['mdc95_ci_low'])}, {f1(md['mdc95_ci_high'])}]</td>"
                    f"<td class='num'>{f1(md['mdc95_chromatic_only'])}</td>"
                    f"<td class='num'>{f1(md['mdc95_exposure_only'])}</td>"
                    f"<td class='num'>{f1(md['mdc95_tarp_upper_bound'])}</td>"
                    f"<td class='num'>{f1(md['mdc95_plan_formula'])}</td>"
                    f"<td class='num'>{n_ex} of {n_all}</td></tr>")
    v["RANKING_ROWS"] = "\n".join(rows)
    best, worst = sens[0], sens[-1]
    v["BEST"], v["WORST"] = label[best["method"]], label[worst["method"]]
    v["BEST_BETA"], v["WORST_BETA"] = f2(best["beta_chromatic"]), f2(worst["beta_chromatic"])
    mdcs = sorted(float(r["mdc95"]) for r in mdc.values())
    v["MDC_MIN"], v["MDC_MAX"] = f1(mdcs[0]), f1(mdcs[-1])
    for key, col in (("CHR", "mdc95_chromatic_only"), ("EXP", "mdc95_exposure_only"), ("TARPB", "mdc95_tarp_upper_bound")):
        vals = sorted(float(r[col]) for r in mdc.values())
        v[f"{key}_MIN"], v[f"{key}_MAX"] = f1(vals[0]), f1(vals[-1])
    for key, col in (("HGB_CHR", "mdc95_chromatic_only"), ("HGB_EXP", "mdc95_exposure_only"),
                     ("HGB_TARPB", "mdc95_tarp_upper_bound")):
        v[key] = f1(mdc["hgb_v2"][col])
    hgb = [o for o in obs if o["method"] == "hgb_v2"]
    tiers = {"trained": [r for r in sens if r["method"] in ("hsv_hue_rule", "gaussian_mixture", "rbf_svm", "hgb_v2")],
             "centroid": [r for r in sens if r["method"] in ("cielab_centroid", "ycbcr_centroid", "m1_centroid")]}
    for name, rs in tiers.items():
        b = sorted(float(r["beta_chromatic"]) for r in rs)
        v[f"BETA_{name.upper()}"] = f"{b[0]:.2f}–{b[-1]:.2f}"
        for key, col in (("MDC", "mdc95"), ("CHR", "mdc95_chromatic_only"), ("EXP", "mdc95_exposure_only")):
            x = sorted(float(mdc[r["method"]][col]) for r in rs)
            v[f"{key}_{name.upper()}"] = f"{x[0]:.1f}–{x[-1]:.1f}"
    nm4 = [o for o in hgb if o["to"] != "M4" and o["exceeds_mdc95"] == "True"]
    v["HGB_NOM4_LIST"] = "; ".join(f"{o['plant']} {o['from']}→{o['to']} ({float(o['change_pts']):+.1f})" for o in nm4)
    v["MDC_HGB"] = f1(mdc["hgb_v2"]["mdc95"])
    v["MDC_HGB_CI"] = f"{f1(mdc['hgb_v2']['mdc95_ci_low'])}\u2013{f1(mdc['hgb_v2']['mdc95_ci_high'])}"
    v["HGB_EXCEED"] = str(sum(o["exceeds_mdc95"] == "True" for o in hgb))
    v["HGB_EXCEED_NOM4"] = str(sum(o["exceeds_mdc95"] == "True" for o in hgb if o["to"] != "M4"))
    v["HGB_PAIRS"] = str(len(hgb))
    v["HGB_PAIRS_NOM4"] = str(sum(o["to"] != "M4" for o in hgb))

    mot = {(r["reference"], r["leaf_pixels"], r["sessions"]): r for r in read(T / "drift_motivation.csv")}
    for ref, R in (("tarp", "T"), ("neutral", "N")):
        for leaf, Lk in (("healthy", "G"), ("all leaf", "L")):
            for sess, S in (("M2-M4", "ALL"), ("M2-M3 (without M4)", "NOM4")):
                r = mot[(ref, leaf, sess)]
                v[f"R_{R}{Lk}_{S}"] = f"{f2(r['r'])} [{f2(r['ci_low'])}, {f2(r['ci_high'])}]"

    caps = read(T / "capture_colour_drift.csv")
    for ref, R in (("tarp", "TARP"), ("neutral", "NEU")):
        for s in ("M2", "M3", "M4"):
            d = [float(c[f"{ref}_dE_vs_M1"]) for c in caps if c["session"] == s]
            v[f"{R}_{s}"] = f1(sum(d) / len(d))
        d = [float(c[f"{ref}_dE_vs_M1"]) for c in caps if c["session"] != "M1"]
        v[f"{R}_MIN"], v[f"{R}_MAX"] = f1(min(d)), f1(max(d))
    for s in ("M1", "M2", "M3", "M4"):
        rg = [float(c["neutral_R_over_G"]) for c in caps if c["session"] == s]
        bg = [float(c["neutral_B_over_G"]) for c in caps if c["session"] == s]
        v[f"RG_{s}"] = f"{min(rg):.2f}–{max(rg):.2f}"
        v[f"BG_{s}"] = f"{min(bg):.2f}–{max(bg):.2f}"
    tr = [float(c["tarp_lin_R"]) for c in caps]
    v["TARP_R_RANGE"] = f"{min(tr):.4f}–{max(tr):.4f}"
    pert = read(T / "drift_perturbations.csv")
    for kind, K in (("measured_pair", "PAIR"), ("measured_pair_tarp", "TPAIR")):
        meas = sorted(float(p["reference_dE"]) for p in pert if p["kind"] == kind)
        v[f"{K}_MED"] = f1(meas[len(meas) // 2])
        v[f"{K}_P95"] = f1(meas[int(round(0.95 * (len(meas) - 1)))])
    v["N_PERT"] = str(len(pert))
    m1 = [c for c in caps if c["session"] == "M1"]
    v["M1_TARP_L_RANGE"] = f"{min(float(c['tarp_L']) for c in m1):.0f}\u2013{max(float(c['tarp_L']) for c in m1):.0f}"

    ms = read(paths.CLASSIFIER / "outputs" / "metrics_summary.csv")
    sen = {(r["plant"], r["visit"][6:]): float(r["pct_senescent"]) for r in ms}
    yel = {(r["plant"], r["visit"][6:]): float(r["pct_yellow"]) for r in ms}
    nac_m4 = [sen[(p, "2026-08-04")] for p in ("plant_01", "plant_02", "plant_03", "plant_04", "plant_05")]
    ccn_m4 = [sen[(p, "2026-08-04")] for p in ("plant_06", "plant_07", "plant_08")]
    v["NAC_M4"] = f"{min(nac_m4):.0f}\u2013{max(nac_m4):.0f}"
    v["CCN_M4"] = f"{min(ccn_m4):.0f}\u2013{max(ccn_m4):.0f}"
    ccn = [k for k in yel if k[0] in ("plant_06", "plant_07", "plant_08")]
    v["CCN_YEL"] = f"{min(yel[k] for k in ccn):.1f}\u2013{max(yel[k] for k in ccn):.1f}"
    v["P05_M4"] = f"{sen[('plant_05', '2026-08-04')]:.1f}"
    v["FIG"] = (paths.rgb_drift("figures")).as_uri()
    v["ATLAS"] = (paths.CLASSIFIER_GRID / "atlas").as_uri()   # grid_point_labeler.py atlas
    return v


# ==========================================================================
# TIMELINE
# ==========================================================================
GANTT = [  # (label, start, end, kind) kind: done | crit | bar | gate | final
    ("Repository check; drift + MDC95 scripts 24\u201325", "2026-12-08", "2026-12-09", "done"),
    ("Table 1 / boxes, class criteria, held-out choice", "2026-12-09", "2026-12-11", "bar"),
    ("Gate 1: criteria and example patches approved", "2026-12-11", None, "gate"),
    ("Grid-point labeller built; point sets generated", "2026-12-09", "2026-12-09", "done"),
    ("Bench test: chart, WB presets, exposure steps", "2026-12-10", "2026-12-13", "bar"),
    ("Calibration + independent labelling (3 raters)", "2026-12-11", "2026-12-15", "crit"),
    ("Accuracy script; re-run 25 with bench gains", "2026-12-12", "2026-12-17", "bar"),
    ("Gate 2: results freeze", "2026-12-18", None, "gate"),
    ("Draft Methods and Results", "2026-12-18", "2026-12-23", "bar"),
    ("Holiday buffer", "2026-12-24", "2027-01-01", "bar"),
    ("Repeat-subset relabel (intra-annotator)", "2027-01-02", "2027-01-05", "bar"),
    ("Draft Background, Discussion", "2026-12-28", "2027-01-08", "bar"),
    ("Full draft to co-authors", "2027-01-08", None, "gate"),
    ("Co-author review, revisions", "2027-01-11", "2027-01-20", "bar"),
    ("Data + code release (licence, Zenodo DOI)", "2027-01-11", "2027-01-20", "bar"),
    ("Submit to Plant Methods", "2027-01-22", None, "final"),
]


def gantt_html():
    d0, d1 = dt.date(2026, 12, 7), dt.date(2027, 1, 24)
    span = (d1 - d0).days
    pos = lambda d: 100.0 * ((d - d0).days) / span
    D = lambda s: dt.date.fromisoformat(s)
    ticks = [dt.date(2026, 12, 7) + dt.timedelta(days=7 * i) for i in range(7)]
    axis = "".join(f"<span class='txt' style='left:{pos(t):.1f}%'>{t.strftime('%b')} {t.day}</span>" for t in ticks)
    rows = [f"<tr class='axis'><td class='lbl'></td><td class='lane'>{axis}</td></tr>"]
    today = f"<span class='today' style='left:{pos(TODAY):.1f}%'></span>"
    for label, s, e, kind in GANTT:
        a = D(s)
        # labels go left of the mark when it ends near the right margin (else they are cut)
        if kind in ("gate", "final"):
            place = (f"right:calc({100 - pos(a):.1f}% + 9px)" if pos(a) > 85
                     else f"left:calc({pos(a):.1f}% + 9px)")
            mark = (f"<span class='dia {'final' if kind == 'final' else ''}' style='left:calc({pos(a):.1f}% - 5px)'></span>"
                    f"<span class='txt' style='{place}'>{a.strftime('%b')} {a.day}</span>")
        else:
            b = D(e) + dt.timedelta(days=1)
            cls = {"done": "bar done", "crit": "bar crit"}.get(kind, "bar")
            place = (f"right:calc({100 - pos(a):.1f}% + 4px)" if pos(b) > 78
                     else f"left:calc({pos(b):.1f}% + 4px)")
            mark = (f"<span class='{cls}' style='left:{pos(a):.1f}%;width:{pos(b) - pos(a):.1f}%'></span>"
                    f"<span class='txt' style='{place}'>{a.strftime('%b')} {a.day}"
                    f"\u2013{D(e).strftime('%b')} {D(e).day}</span>")
        bold = " style='font-weight:600'" if kind == "final" else ""
        rows.append(f"<tr><td class='lbl'{bold}>{label}</td><td class='lane'>{today}{mark}</td></tr>")
    return "<table class='gantt'>" + "\n".join(rows) + "</table>"


# ==========================================================================
# BUILD
# ==========================================================================
def render(name, v):
    src = (HERE / f"{name}.template.html").read_text(encoding="utf-8")
    v = dict(v, GANTT=gantt_html(), CSS=(HERE / "paper_docs.css").as_uri())
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", src)) - set(v))
    if missing:
        raise SystemExit(f"[!] {name}: no value for {missing}")
    html = re.sub(r"\{\{(\w+)\}\}", lambda m: str(v[m.group(1)]), src)
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    out_html = build / f"{name}.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def print_pdf(html, pdf):
    exe = next((b for b in BROWSERS if os.path.exists(b)), None)
    if exe is None:
        raise SystemExit("[!] Neither Edge nor Chrome found")
    tmp = html.with_suffix(".pdf")
    tmp.unlink(missing_ok=True)
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={tmp}", html.as_uri()],
                   check=True, capture_output=True, timeout=180)
    size = -1                                    # Edge may return before another process has written the file
    for _ in range(60):
        now = tmp.stat().st_size if tmp.exists() else 0
        if now >= 10_000 and now == size:
            break
        size = now
        time.sleep(1)
    else:
        raise SystemExit(f"[!] {exe} did not write {tmp}")
    tmp.replace(pdf)


def main():
    v = values()
    for name in DOCUMENTS:
        html = render(name, v)
        pdf = HERE / f"{name}.pdf"
        print_pdf(html, pdf)
        print(f"[OK] {pdf}  ({pdf.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
