"""
run_all.py
==========
Reproduces EVERY result of the framework, from the raw captures in data/
to the figures of the extended abstract, in dependency order:

    python run_all.py                 full run (~1 h on an RTX 5060 laptop)
    python run_all.py --list          only print the numbered steps
    python run_all.py --from 14       resume from step 14 (after a failure)
    python run_all.py --only 20 21    run only those steps
    python run_all.py --stage F       run only the steps of one stage

Stages A-E need data/, raw_data/, models/ and deliverables/, which are not in
this repository (docs/DATA_MANIFEST.md says how to restore them). Stage F does
not use them: it needs the local folders of hsv_hgb_v2_classifier/.

Each step is one script run as a separate process (the same command you
would type by hand, see README.md), so a step that fails stops the run and
the steps before it do not have to be repeated. The log with the duration
of each step is written to outputs/run_log.txt.

STAGES
------
  A. Indices        cubes + leaf indices for the 3 mask methods, then the
                    statistics (07 -> 06 -> 08) and the per-mission descriptives
                    (17) of each method, plus the didactic figure (10, once).
                    The first run_pipeline.py builds the 24 reflectance cubes
                    (~20 min); the other two reuse them.
  B. Segmentation   comparison of mask methods (12 -> 13, 14), RGB->MS
                    transfer audit (11, 15), backend comparison (09) and the
                    RGB colorimetry of the 4 missions (16).
  C. Severity       Mission 4 ingest (22) -> HSV severity (19) -> CIELAB
                    baseline severity (20), GNDVI baseline severity (21) and the
                    yellow -> brown chromatic range of the damaged pixels (23).
                    STRICT order: 19 writes the sub-sample coordinates that
                    20 and 21 read, 22 writes the Mission 4 masks, and 23
                    imports 20 and checks its numbers before drawing.
  D. Diagnostics    saturation / plastic-vs-leaf diagnostic of 5 captures.
  E. Deliverables   figures of the extended abstract.
  F. RGB paper      the seven per-pixel severity classifiers (24) -> colour-drift
                    sensitivity and MDC95 (25) -> paired comparison of the classifiers
                    (26), one-factor decision-rule analysis (30), image
                    diagnostics (27), sensitivity checks (28) and
                    independent point ratings when complete (29).
                    Scripts 24, 25, 27 and 30 READ the photos, 3-class
                    masks and HGB v2 model of hsv_hgb_v2_classifier/ (produced
                    there by `python autolabel_color_hsv_v2.py all`, not by this
                    runner) and need no cube, mask npz or GPU.

Requirements: exiftool for the first step (cubes) and SAM2 (torch cu128 +
sam2 + checkpoint in models/) for every step that uses the sam2 method and
for scripts 12 and 22. See docs/USAGE_GUIDE.md.

Script 18 is NOT part of the run: it is interactive (boxes are drawn with
the mouse) and nothing else depends on it.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).parent
ROOT = BASE.parent
METHODS = ("exg", "spectral", "sam2")

# Captures of the saturation / plastic-vs-leaf diagnostic (stage D).
DIAGNOSTIC_CAPTURES = [("plant_01", "2026-07-14"), ("plant_01", "2026-07-20"),
                       ("plant_03", "2026-07-20"), ("plant_06", "2026-07-20"),
                       ("plant_08", "2026-07-20")]


def build_steps():
    steps = []                                   # (stage, script, args)
    for m in METHODS:
        steps.append(("A", "run_pipeline.py", [m]))
    for m in METHODS:
        for script in ("07_full_metrics.py", "06_advanced_statistics.py",
                       "08_metric_figures.py", "17_mission_descriptives.py"):
            steps.append(("A", script, [m]))
    # Synthetic-data figure: identical for every method, so it is made once.
    steps.append(("A", "10_explanatory_figure.py", ["exg"]))

    steps += [("B", "12_mask_evaluation.py", []),
              ("B", "13_mask_figures.py", []),
              ("B", "14_exg_vs_sam2.py", []),
              ("B", "11_rgb_mask.py", []),
              ("B", "15_mask_transfer.py", ["exg"]),
              ("B", "15_mask_transfer.py", ["sam2"]),
              ("B", "09_segmentation.py", []),
              ("B", "16_rgb_color_missions.py", [])]

    steps += [("C", "22_mission4_ingest.py", []),
              ("C", "19_color_severity.py", ["--severity-only"]),
              ("C", "20_baseline_severity.py", []),
              ("C", "21_gndvi_baseline_severity.py", []),
              ("C", "23_color_range_analysis.py", [])]

    for plant, visit in DIAGNOSTIC_CAPTURES:
        steps.append(("D", "test_full_diagnostic.py", [plant, visit]))
    steps.append(("D", "test_saturation.py", ["plant_01", "2026-07-20"]))

    steps.append(("E", str(ROOT / "deliverables" / "extended_abstract" / "make_figures.py"), []))

    steps += [("F", "24_rgb_severity_classifiers.py", []),
              ("F", "25_drift_sensitivity_mdc.py", []),
              ("F", "26_classifier_comparison.py", []),
              ("F", "30_decision_rule_analysis.py", []),
              ("F", "27_image_quality.py", []),
              ("F", "28_rgb_robustness.py", []),
              ("F", "31_floor_region_check.py", []),
              ("F", "29_point_validation.py", [])]
    return steps


def missing_inputs(stages):
    """Input folders that the chosen stages need and that are not there."""
    need = []
    if stages & set("ABCD"):
        need += [ROOT / "data"]
    if stages & set("ABC"):
        need += [ROOT / "models"]
    if stages & set("BC"):
        need += [ROOT / "raw_data"]
    if "E" in stages:
        need += [ROOT / "deliverables"]
    if "F" in stages:
        need += [ROOT / "hsv_hgb_v2_classifier" / d for d in ("plant_dataset", "masks_3class", "outputs", "models")]
    return [p.relative_to(ROOT).as_posix() + "/" for p in need if not p.is_dir()]


def label(script, args):
    return " ".join([Path(script).name] + args)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    ap.add_argument("--from", dest="start", type=int, default=1,
                    help="first step to run (1-based)")
    ap.add_argument("--only", type=int, nargs="+", help="run only these steps")
    ap.add_argument("--stage", nargs="+", choices=list("ABCDEF"), help="run only these stages")
    a = ap.parse_args()

    steps = build_steps()
    if a.list:
        for i, (stage, script, args) in enumerate(steps, 1):
            print(f"{i:3d}  [{stage}]  {label(script, args)}")
        return

    chosen = [i for i in range(1, len(steps) + 1)
              if (i in a.only if a.only else i >= a.start)
              and (not a.stage or steps[i - 1][0] in a.stage)]
    if not chosen:
        raise SystemExit("[!] no step matches those options (see --list)")
    missing = missing_inputs({steps[i - 1][0] for i in chosen})
    if missing:
        raise SystemExit("[!] missing inputs: " + ", ".join(missing) + "\n    See docs/DATA_MANIFEST.md, "
                         "or run only the RGB paper with --stage F")
    log_path = BASE / "outputs" / "run_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    t_total = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== run_all.py  {time.strftime('%Y-%m-%d %H:%M:%S')}  "
                  f"python {sys.version.split()[0]}  steps {chosen[0]}-{chosen[-1]} ===\n")
        for i in chosen:
            stage, script, args = steps[i - 1]
            name = label(script, args)
            print(f"\n{'#' * 72}\n# step {i}/{len(steps)}  [{stage}]  {name}\n{'#' * 72}", flush=True)
            t0 = time.time()
            # UTF-8 output: some scripts print symbols (×, Δ, ²) that the
            # default Windows console code page cannot encode.
            env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
            rc = subprocess.call([sys.executable, script, *args], cwd=BASE, env=env)
            dt = time.time() - t0
            status = "ok" if rc == 0 else f"FAILED (exit {rc})"
            log.write(f"{i:3d}  [{stage}]  {name:<48s} {dt:7.1f} s  {status}\n")
            log.flush()
            if rc != 0:
                sys.exit(f"\nStep {i} ({name}) failed. Fix it and resume with:\n"
                         f"    python run_all.py --from {i}")
        log.write(f"    total {time.time() - t_total:.0f} s\n")
    print(f"\nAll {len(chosen)} steps finished in {(time.time() - t_total) / 60:.1f} min. "
          f"Log: {log_path}")


if __name__ == "__main__":
    main()
