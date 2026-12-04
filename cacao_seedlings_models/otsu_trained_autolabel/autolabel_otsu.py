"""
3-class auto-labelling (0 background, 1 green, 2 brown, 3 yellow) trained with
the manual corrections made with sam_cacao_labeler_3class.py.

Everything is written to "outputs/" next to this file. It only READS:
  - plant_dataset/                                    (photos and manual masks)
  - chlorosis_3class_labeling/outputs/masks_3class/<plant>/dataset/
        annotators/<ANNOTATOR>/masks/                 (corrections, Gissel by default)
  - functions of leaf_autolabel_sam.py, leaf_autolabel_v3.py,
    refine_colors.py and label_chlorosis.py (imported, not modified)

STEPS (the "all" command = the three in a row):

  train      Plant contour. Retrains v3 (HistGradientBoosting) and the tuned
             SAM 2.1 Hiera B+ with the corrected photos (before: 9 manual ones
             of 3 plants; now: the corrections of 4 plants). Leave-one-plant-out
             cross-validation. The 3-class corrections are turned into a 0/1
             contour (outputs/models/training_contours) because the v3 reader
             erases the value 3.

  calibrate  Colour. With the corrected labels (inside the corrected contour,
             to measure only the colour) it compares, always OUT OF SAMPLE:
               ranges  original (H 22 / 35) | global calibrated | per plant
               cut     fixed                | per-photo Otsu
             - global calibrated: H cuts that maximise the mean IoU of the 3
               classes on the OTHER plants (leaving one plant out)
             - per plant: cuts of the same plant with its OTHER photos
               (leaving one photo out); only used if they beat the global ones
             - Otsu: in each photo and each boundary (brown/yellow, yellow/green)
               the Otsu threshold is searched in a +-10 window around the cut;
               it is used only if there is a valley (bimodal) and it lies <= 6
               from the cut; otherwise the fixed cut. Same as the otsu of
               refine_colors.
             S >= 40, V >= 55 and H 5-95 (foliage) stay as in the metrics file;
             what is calibrated are the hue boundaries.
             The "dark brown" rule is also tested (inside the plant,
             H <= 30, S >= 60, V < 55 -> brown), derived from what was corrected.
             The combination with the best out-of-sample mean IoU wins (on a
             tie, the simplest). The chosen method and cuts are stored in
             outputs/color_calibration/hsv_ranges.json and "label" uses them.

             Result with Gissel's 15 corrections: fixed 22/35 (IoU 96.8)
             beats Otsu (95.5); the per-plant cuts come out 22/35 in all 4
             plants (not needed) and "dark brown" makes it worse (95.4).
             NOTE: the corrections started from masks made with 22/35, so the
             labels inherit those boundaries and favour "fixed".

  label      The 32 photos. The corrected ones are copied as they are (they are
             the ground truth). The rest: contour with the retrained v3 + SAM
             (without the stone marker), colour with the winning method and the
             ranges of its plant. Masks in labeler format:
               outputs/masks/<plant>/dataset/masks|overlays
             (they can be opened with sam_cacao_labeler_3class.py --masks ...)

Usage (from the cacao_seedlings_models folder):
  python otsu_trained_autolabel/autolabel_otsu.py all
  python otsu_trained_autolabel/autolabel_otsu.py calibrate
  python otsu_trained_autolabel/autolabel_otsu.py label
"""

import os
import sys
sys.dont_write_bytecode = True
import csv
import json
import time
import glob
import shutil
import argparse
import importlib.util

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import leaf_autolabel_v3 as h  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("refine_colors", os.path.join(ROOT, "color_refinement_kmeans_otsu", "refine_colors.py"))
EC = _load("label_chlorosis", os.path.join(ROOT, "chlorosis_3class_labeling", "label_chlorosis.py"))

DATASET = os.path.join(ROOT, "plant_dataset")
MASK3 = os.path.join(ROOT, "chlorosis_3class_labeling", "outputs", "masks_3class")
OLD_SAM = os.path.join(ROOT, "leaf_autolabel_sam_trial")
OUT = os.path.join(HERE, "outputs")
MODELS = os.path.join(OUT, "models")
CALIB = os.path.join(OUT, "color_calibration")
SAM_MODEL_FILENAME = "sam2_leaves_tuned.pt"     # = leaf_autolabel_sam.S.MODEL_FILENAME (without importing torch)
PROTECTED = [DATASET, MASK3, OLD_SAM, os.path.join(ROOT, "color_refinement_kmeans_otsu"),
             os.path.join(ROOT, "chlorosis_3class_labeling"), os.path.join(ROOT, "leaf_autolabel_trial")]

GREEN, BROWN, YELLOW = EC.GREEN, EC.BROWN, EC.YELLOW
CLS = (GREEN, BROWN, YELLOW)
NAMES = {GREEN: "green", BROWN: "brown", YELLOW: "yellow"}


class K:
    CUTS_ORIG = (22, 35)          # brown < 22 <= yellow < 35 <= green (metrics file)
    T1_GRID = range(12, 31)
    T2_GRID = range(26, 48)
    MIN_GAP = 3
    OTSU_HALF = 10                # Otsu window around each cut
    OTSU_CLAMP = 6                # Otsu only if it lies <= 6 from the cut
    VALLEY_MAX = 0.85
    OTSU_MIN_PX = 3000
    PER_PLANT_GAIN = 0.5          # mean IoU points the per-plant range must gain
    ANNOTATOR = "Gissel"
    # "Dark brown" rule (from the corrections: dry leaves in shadow, V ~30):
    # inside the plant, warm + saturated + dark hue (V < 55) -> brown
    DARK_H_MAX = 30
    DARK_S_MIN = 60
    DARK_V_MIN = 12


# ==========================================
# DATA
# ==========================================

def check_out(path):
    o = os.path.normcase(os.path.abspath(path))
    for p in PROTECTED:
        p = os.path.normcase(os.path.abspath(p))
        if o == p or o.startswith(p + os.sep):
            raise SystemExit(f"[!] The output cannot be inside {p}")


def corrections(annotator):
    """{mask_file: path} of the annotator's corrections."""
    out = {}
    for p in sorted(glob.glob(os.path.join(MASK3, "plant_*", "dataset", "annotators", annotator, "masks", "*_mask.tif"))):
        out[os.path.basename(p)] = p
    return out


def all_photos():
    return RC.collect(DATASET, OLD_SAM)   # 32 photos with a previous contour


def plant_of(path):
    return os.path.basename(os.path.dirname(os.path.dirname(path)))


def mask_name(fname):
    return os.path.splitext(fname)[0] + "_mask.tif"


# ==========================================
# 1. TRAIN CONTOUR
# ==========================================

def cmd_train(a):
    import leaf_autolabel_sam as sam
    corr = corrections(a.annotator)
    if not corr:
        raise SystemExit(f"[!] There are no corrections by {a.annotator} in {MASK3}")
    cdir = os.path.join(MODELS, "training_contours")
    paths = {}
    for name, p in corr.items():
        plant = p.split(os.sep)[-6]
        d = os.path.join(cdir, plant)
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, name)
        m = RC.read_mask(p)
        img_path = glob.glob(os.path.join(DATASET, plant, "visit_*", name.replace("_mask.tif", ".JPG")))[0]
        _, profile = RC.read_image(img_path)
        RC.save_mask((m > 0).astype(np.uint8), out, profile)
        paths[name] = out
    print(f"[*] {len(paths)} corrections by {a.annotator} -> 0/1 contours in {cdir}")

    original_scan = h.scan_dataset

    def labeled_scan(root):
        items = original_scan(root)
        for it in items:
            it["manual_mask"] = paths.get(mask_name(it["file"]))   # only the corrected ones
        return items

    h.scan_dataset = labeled_scan
    sam.command_train(argparse.Namespace(dataset=DATASET, output=MODELS, steps=a.steps, jobs=a.jobs))


# ==========================================
# 2. CALIBRATE COLOUR
# ==========================================

def otsu_int(values, lo, hi):
    hist = np.bincount(values - lo, minlength=hi - lo)[:hi - lo].astype(np.float64)
    p = hist / max(hist.sum(), 1)
    lv = np.arange(lo, hi)
    w = np.cumsum(p)
    mu = np.cumsum(p * lv)
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    k = int(np.argmax(sb[:-1]))
    return int(lv[k] + 1), hist


def adaptive_cut(Hf, center):
    lo, hi = center - K.OTSU_HALF, center + K.OTSU_HALF
    v = Hf[(Hf >= lo) & (Hf < hi)].astype(np.int64)
    if v.size < K.OTSU_MIN_PX:
        return center, False, 1.0
    t, hist = otsu_int(v, lo, hi)
    sm = np.convolve(hist, np.ones(3) / 3, mode="same")
    i = t - lo
    if i <= 0 or i >= len(sm):
        return center, False, 1.0
    ratio = float(sm[i] / max(min(sm[:i].max(), sm[i:].max()), 1e-9))
    ok = ratio < K.VALLEY_MAX and abs(t - center) <= K.OTSU_CLAMP
    return (t if ok else center), ok, ratio


def cuts_for(col, base, use_otsu):
    if not use_otsu:
        return tuple(base), (False, False)
    Hf = col["H"][col["foliage"]]
    t1, ok1, _ = adaptive_cut(Hf, base[0])
    t2, ok2, _ = adaptive_cut(Hf, base[1])
    if t2 - t1 < K.MIN_GAP:
        return tuple(base), (False, False)
    return (t1, t2), (ok1, ok2)


def dark_brown(col):
    H, S, V = col["H"], col["S"], col["V"]
    return (col["pm"] & (H >= EC.C.H_FOLIAGE[0]) & (H <= K.DARK_H_MAX) & (S >= K.DARK_S_MIN)
            & (V >= K.DARK_V_MIN) & (V < EC.C.V_MIN))


def label(col, cuts, dark=False):
    """Hue ranges -> class in the foliage; the rest by neighbour (as label_chlorosis 'ranges')."""
    t1, t2 = cuts
    H, fol = col["H"], col["foliage"]
    known = np.zeros(fol.shape, np.uint8)
    rc = np.where(H < t1, BROWN, np.where(H < t2, YELLOW, GREEN)).astype(np.uint8)
    known[fol] = rc[fol]
    known[col["pale_dry"]] = BROWN
    if dark:
        known[dark_brown(col)] = BROWN
    known[~col["pm"]] = 0
    return EC.finish(col["pm"], known)


def confusion(pred, gt, pm):
    cm = np.zeros((4, 4), np.int64)
    np.add.at(cm, (gt[pm].astype(np.int64), pred[pm].astype(np.int64)), 1)
    return cm


def scores(cm):
    iou = {}
    for c in CLS:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        iou[NAMES[c]] = 100.0 * tp / max(tp + fp + fn, 1)
    acc = 100.0 * sum(cm[c, c] for c in CLS) / max(cm[1:, :].sum(), 1)
    return {"miou": float(np.mean(list(iou.values()))), "accuracy": float(acc), **{f"iou_{k}": v for k, v in iou.items()}}


def hue_hist(col, gt):
    """counts[H, true class] in the foliage (to search cuts instantly)."""
    fol = col["foliage"]
    hist = np.zeros((180, 4), np.int64)
    np.add.at(hist, (col["H"][fol].astype(np.int64), gt[fol].astype(np.int64)), 1)
    return hist


def fit_cuts(hists):
    """Cuts (t1, t2) that maximise the mean IoU of the 3 classes in the foliage."""
    tot = np.sum(hists, axis=0)                       # [H, class]
    cum = np.vstack([np.zeros((1, 4), np.int64), np.cumsum(tot, axis=0)])   # cum[t] = sum H < t
    totc = tot.sum(0)
    best, best_s = K.CUTS_ORIG, -1.0
    for t1 in K.T1_GRID:
        for t2 in K.T2_GRID:
            if t2 - t1 < K.MIN_GAP:
                continue
            # pred brown: H<t1 | yellow: t1<=H<t2 | green: H>=t2 ; rows = true class
            pc = cum[t1]
            pa = cum[t2] - cum[t1]
            pv = totc - cum[t2]
            s = []
            for c, pred in ((BROWN, pc), (YELLOW, pa), (GREEN, pv)):
                tp = pred[c]
                s.append(tp / max(pred.sum() + totc[c] - tp, 1))
            sc = float(np.mean(s))
            if sc > best_s:
                best, best_s = (t1, t2), sc
    return best, 100 * best_s


def load_corrected(annotator):
    recs = []
    for name, p in corrections(annotator).items():
        plant = p.split(os.sep)[-6]
        ip = glob.glob(os.path.join(DATASET, plant, "visit_*", name.replace("_mask.tif", ".JPG")))[0]
        img, profile = RC.read_image(ip)
        g = RC.read_mask(p)
        col = EC.plant_color(img, g > 0)
        y0, y1, x0, x1 = col["box"]
        gt = g[y0:y1, x0:x1]
        recs.append(dict(plant=plant, visit=os.path.basename(os.path.dirname(ip)), name=name, ip=ip, img=img,
                         profile=profile, g=g, col=col, gt=gt, hist=hue_hist(col, gt)))
    return recs


COMBOS = [(rng, otsu, dark) for rng in ("original", "global", "per_plant")
          for otsu in (False, True) for dark in (False, True)]


def combo_name(rng, otsu, dark=False):
    return f"{rng}+{'otsu' if otsu else 'fixed'}" + ("+dark" if dark else "")


def cmd_calibrate(a):
    os.makedirs(CALIB, exist_ok=True)
    t0 = time.time()
    recs = load_corrected(a.annotator)
    plants = sorted({r["plant"] for r in recs})
    print(f"[*] {len(recs)} photos corrected by {a.annotator} ({', '.join(plants)}), colour read in {time.time() - t0:.0f} s")

    # out-of-sample cuts
    lopo = {p: fit_cuts([r["hist"] for r in recs if r["plant"] != p]) for p in plants}
    for p, (c, s) in lopo.items():
        print(f"    global cuts without {p}: brown<{c[0]} yellow<{c[1]} (training IoU {s:.1f})")

    rows, cms = [], {combo_name(*c): np.zeros((4, 4), np.int64) for c in COMBOS}
    cms["reference_ranges_kmeans"] = np.zeros((4, 4), np.int64)
    cm_plant = {p: {k: np.zeros((4, 4), np.int64) for k in cms} for p in plants}
    for r in recs:
        same = [x["hist"] for x in recs if x["plant"] == r["plant"] and x is not r]
        bases = {"original": K.CUTS_ORIG, "global": lopo[r["plant"]][0],
                 "per_plant": fit_cuts(same)[0] if same else lopo[r["plant"]][0]}
        row = {"plant": r["plant"], "visit": r["visit"], "file": r["name"].replace("_mask.tif", ".JPG")}
        for rng, otsu, dark in COMBOS:
            cuts, used = cuts_for(r["col"], bases[rng], otsu)
            pred = label(r["col"], cuts, dark)
            cm = confusion(pred, r["gt"], r["col"]["pm"])
            k = combo_name(rng, otsu, dark)
            cms[k] += cm
            cm_plant[r["plant"]][k] += cm
            row[f"miou_{k}"] = round(scores(cm)["miou"], 2)
            row[f"cuts_{k}"] = f"{cuts[0]}/{cuts[1]}" + (" otsu" + "".join("1" if u else "0" for u in used) if otsu else "")
        # reference: the automatic mask the correction started from (biased in its favour)
        auto = RC.read_mask(os.path.join(MASK3, r["plant"], "dataset", "masks", r["name"]))
        y0, y1, x0, x1 = r["col"]["box"]
        ap = auto[y0:y1, x0:x1]
        cm = confusion(ap, r["gt"], r["col"]["pm"] & (ap > 0))
        cms["reference_ranges_kmeans"] += cm
        cm_plant[r["plant"]]["reference_ranges_kmeans"] += cm
        row["miou_reference_ranges_kmeans"] = round(scores(cm)["miou"], 2)
        rows.append(row)
        print(f"    {r['plant']} {r['visit'][6:]}: " + " | ".join(
            f"{combo_name(*c)} {row['miou_' + combo_name(*c)]:.1f}" for c in COMBOS if c[0] == "original"), flush=True)

    with open(os.path.join(CALIB, "per_image_evaluation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for k, cm in cms.items():
        s = scores(cm)
        summary.append({"method": k, **{kk: round(v, 2) for kk, v in s.items()},
                        **{f"miou_{p}": round(scores(cm_plant[p][k])["miou"], 2) for p in plants}})
    with open(os.path.join(CALIB, "methods_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\n=== Out-of-sample colour (IoU % on the corrected photos) ===")
    print(f"    {'method':28s} {'mean IoU':>9s} {'green':>6s} {'brown':>6s} {'yellow':>8s} {'accuracy':>9s}  " + " ".join(f"{p[-2:]:>5s}" for p in plants))
    for s in summary:
        print(f"    {s['method']:28s} {s['miou']:9.2f} {s['iou_green']:6.1f} {s['iou_brown']:6.1f} {s['iou_yellow']:8.1f} {s['accuracy']:9.2f}  "
              + " ".join(f"{s['miou_' + p]:5.1f}" for p in plants))

    # --- decision ---
    cand = [s for s in summary if s["method"] != "reference_ranges_kmeans"]
    # on a tie the simplest option wins (original < global, fixed < otsu, without < with dark)
    order = {combo_name(*c): i for i, c in enumerate(sorted(COMBOS, key=lambda c: (c[0] != "original", c[1], c[2])))}
    best_global = max((s for s in cand if not s["method"].startswith("per_plant")),
                      key=lambda s: (round(s["miou"], 2), -order[s["method"]]))
    parts = best_global["method"].split("+")
    rng_global, otsu, dark = parts[0], parts[1] == "otsu", "dark" in parts
    suffix = "+dark" if dark else ""
    fixed_vs_otsu = {m: next(s["miou"] for s in cand if s["method"] == f"{rng_global}+{m}{suffix}") for m in ("fixed", "otsu")}
    final_global, _ = fit_cuts([r["hist"] for r in recs]) if rng_global == "global" else (K.CUTS_ORIG, None)
    per_plant = {}
    pp_key = f"per_plant+{'otsu' if otsu else 'fixed'}{suffix}"
    for p in plants:
        gain = scores(cm_plant[p][pp_key])["miou"] - scores(cm_plant[p][best_global["method"]])["miou"]
        own = fit_cuts([r["hist"] for r in recs if r["plant"] == p])[0]
        use = gain >= K.PER_PLANT_GAIN
        per_plant[p] = {"cuts": list(own) if use else list(final_global),
                        "source": f"own cuts of {p} (+{gain:.2f} out-of-sample IoU)" if use
                        else f"global (the own cuts of {p} changed {gain:+.2f} out-of-sample IoU)",
                        "own_cuts": list(own), "per_plant_gain": round(gain, 2)}
    cfg = {
        "method": "otsu" if otsu else "fixed",
        "dark_brown": dark,
        "dark_brown_rule": {"H_max": K.DARK_H_MAX, "S_min": K.DARK_S_MIN, "V": [K.DARK_V_MIN, EC.C.V_MIN]},
        "fixed_vs_otsu_iou": fixed_vs_otsu,
        "chosen_method": best_global["method"],
        "ranges": rng_global,
        "global_cuts": list(final_global),
        "per_plant": per_plant,
        "plants_without_corrections": "use the global cuts",
        "fixed_params": {"S_min": EC.C.S_MIN, "V_min": EC.C.V_MIN, "H_foliage": list(EC.C.H_FOLIAGE)},
        "otsu": {"window": K.OTSU_HALF, "max_deviation": K.OTSU_CLAMP, "valley_max": K.VALLEY_MAX},
        "annotator": a.annotator, "corrected_photos": len(recs),
        "note": "brown: H < c1 | yellow: c1 <= H < c2 | green: c2 <= H <= 95 (OpenCV H 0-179)",
    }
    with open(os.path.join(CALIB, "hsv_ranges.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    hist_figure(recs, plants, cfg, os.path.join(CALIB, "hue_per_corrected_class.png"))
    print(f"\n[*] Chosen: {best_global['method']} | ranges {rng_global} + {'Otsu' if otsu else 'fixed'} "
          f"(fixed {fixed_vs_otsu['fixed']:.2f} vs otsu {fixed_vs_otsu['otsu']:.2f} mean IoU); "
          f"global cuts brown<{final_global[0]} yellow<{final_global[1]}")
    for p, v in per_plant.items():
        print(f"    {p}: {v['cuts'][0]}/{v['cuts'][1]} -> {v['source']}")
    print(f"[OK] Calibration in {CALIB}")
    return cfg


def hist_figure(recs, plants, cfg, path):
    plt = RC._plt()
    colors = {GREEN: "#2e9e44", YELLOW: "#e0b400", BROWN: "#8a4b14"}
    fig, axs = plt.subplots(1, len(plants) + 1, figsize=(4 * (len(plants) + 1), 3.2), sharey=False)
    groups = [("all", recs)] + [(p, [r for r in recs if r["plant"] == p]) for p in plants]
    for ax, (title, rs) in zip(axs, groups):
        tot = np.sum([r["hist"] for r in rs], axis=0)
        for c in (GREEN, YELLOW, BROWN):
            y = tot[:, c] / max(tot[:, c].sum(), 1)
            ax.plot(np.arange(180), 100 * y, color=colors[c], lw=2, label=f"{NAMES[c]} ({K.ANNOTATOR})")
        cuts = cfg["global_cuts"] if title == "all" else cfg["per_plant"][title]["cuts"]
        for t, ls in zip(K.CUTS_ORIG, (":", ":")):
            ax.axvline(t, color="#9c9a92", ls=ls, lw=1.2)
        for t in cuts:
            ax.axvline(t, color="#0b0b0b", lw=1.5)
        ax.set_xlim(0, 80)
        ax.set_title(f"{title}: cuts {cuts[0]}/{cuts[1]}", fontsize=9, color="#0b0b0b")
        ax.set_xlabel("OpenCV H (foliage)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("% of the pixels of each class")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("True hue of each class according to the corrections (dotted line: original 22/35; solid: cuts used)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ==========================================
# 3. LABEL
# ==========================================

def cmd_label(a):
    import joblib
    import torch
    import leaf_autolabel_sam as sam
    cfg_path = os.path.join(CALIB, "hsv_ranges.json")
    for p in (cfg_path, os.path.join(MODELS, h.C.MODEL_FILENAME), os.path.join(MODELS, sam.S.MODEL_FILENAME)):
        if not os.path.exists(p):
            raise SystemExit(f"[!] Missing {p}: run 'train' and 'calibrate' (or 'all').")
    with open(cfg_path) as f:
        cfg = json.load(f)
    use_otsu = cfg["method"] == "otsu"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3 = joblib.load(os.path.join(MODELS, h.C.MODEL_FILENAME))
    model = sam.load_tuned(os.path.join(MODELS, sam.S.MODEL_FILENAME), device) if device.type == "cuda" else None
    if model is None:
        print("[!] No GPU: the contour is made with v3 only.")
    corr = corrections(a.annotator)
    mroot = os.path.join(OUT, "masks")
    pdir = os.path.join(OUT, "panels")
    os.makedirs(pdir, exist_ok=True)
    EC.RC.C.CLASS_RGB = EC.C.CLASS_RGB
    rows = []
    for plant, visit, fname, ip, prev_mp, _ in all_photos():
        t0 = time.time()
        base = os.path.splitext(fname)[0]
        mdir = os.path.join(mroot, plant, "dataset", "masks")
        odir = os.path.join(mroot, plant, "dataset", "overlays")
        os.makedirs(mdir, exist_ok=True)
        os.makedirs(odir, exist_ok=True)
        img, profile = RC.read_image(ip)
        row = {"plant": plant, "visit": visit, "file": fname}
        cp = corr.get(mask_name(fname))
        if cp:
            shutil.copyfile(cp, os.path.join(mdir, mask_name(fname)))      # identical to the correction
            full = RC.read_mask(cp)
            pm = full > 0
            col = EC.plant_color(img, pm)
            y0, y1, x0, x1 = col["box"]
            lab = full[y0:y1, x0:x1]
            row.update(origin=f"corrected ({a.annotator})", cuts="", otsu="", contour_change_vs_previous_pct="")
        else:
            Hh, Ww = img.shape[:2]
            small, _ = h.resize_to_work(img)
            valid = h.valid_area(small)
            pr, guide, _ = h.predict_prob(v3, small, valid)
            coarse = sam.v3_full_mask(pr, guide, valid, (Hh, Ww), (v3["t_high"], v3["t_low"]))
            if model is not None:
                pr_full = cv2.resize(pr, (Ww, Hh), interpolation=cv2.INTER_LINEAR)
                vfull = cv2.resize(valid.astype(np.uint8), (Ww, Hh), interpolation=cv2.INTER_NEAREST) > 0
                pm = sam.refine(model, img, pr_full, coarse, vfull, device)
            else:
                pm = coarse
            pm, _ = EC.drop_marker(pm)
            col = EC.plant_color(img, pm)
            pc = cfg["per_plant"].get(plant, {}).get("cuts", cfg["global_cuts"])
            cuts, used = cuts_for(col, pc, use_otsu)
            lab = label(col, cuts, cfg.get("dark_brown", False))
            y0, y1, x0, x1 = col["box"]
            full = np.zeros(pm.shape, np.uint8)
            full[y0:y1, x0:x1] = lab
            RC.save_mask(full, os.path.join(mdir, mask_name(fname)), profile)
            prev = RC.read_mask(prev_mp) > 0
            change = 100.0 * np.count_nonzero(prev ^ pm) / max(np.count_nonzero(prev), 1)
            row.update(origin="automatic (retrained v3+SAM)" if model is not None else "automatic (v3)",
                       cuts=f"{cuts[0]}/{cuts[1]}", otsu="".join("1" if u else "0" for u in used) if use_otsu else "no",
                       contour_change_vs_previous_pct=round(change, 2))
        RC.save_overlay(img, full, os.path.join(odir, base + "_overlay.jpg"))
        row.update(EC.metrics(col, lab, img.shape))
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        # panel: photo | final mask | previous (chlorosis_3class_labeling)
        old = RC.read_mask(os.path.join(MASK3, plant, "dataset", "masks", mask_name(fname)))
        crop = col["crop"]
        s = 420 / float(crop.shape[1])
        size = (420, max(1, int(crop.shape[0] * s)))
        b = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        tiles = [RC.label_tile(b.copy(), "photo"),
                 RC.label_tile(EC.tint(b, cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST), 0.6),
                               "corrected" if cp else "new"),
                 RC.label_tile(EC.tint(b, cv2.resize(old[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST), 0.6),
                               "previous")]
        cv2.imwrite(os.path.join(pdir, f"{plant}_{base}.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"[+] {plant} {visit[6:]} {row['origin']:34s} cuts {row['cuts'] or '-':>8s} otsu {row['otsu'] or '-':>3s} | "
              f"green {row['pct_green']:5.1f} yellow {row['pct_yellow']:5.1f} brown {row['pct_brown']:5.1f} | {row['seconds']} s", flush=True)
    with open(os.path.join(OUT, "metrics_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    EC.series_figure(rows, os.path.join(OUT, "composition_per_visit.png"))
    print(f"[OK] Masks in {mroot} | metrics in metrics_summary.csv")


def main():
    ap = argparse.ArgumentParser(description="3-class auto-labelling trained with corrections (calibrated otsu/fixed)")
    ap.add_argument("command", choices=("train", "calibrate", "label", "all"))
    ap.add_argument("--annotator", default=K.ANNOTATOR)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--jobs", type=int, default=h.C.WORKERS)
    ap.add_argument("--retrain", action="store_true", help="with 'all', retrain even if the models already exist")
    a = ap.parse_args()
    check_out(OUT)
    os.makedirs(OUT, exist_ok=True)
    if a.command in ("train", "all"):
        if a.command == "all" and not a.retrain and os.path.exists(os.path.join(MODELS, SAM_MODEL_FILENAME)):
            print("[*] Models already trained (use --retrain to repeat)")
        else:
            cmd_train(a)
    if a.command in ("calibrate", "all"):
        cmd_calibrate(a)
    if a.command in ("label", "all"):
        cmd_label(a)


if __name__ == "__main__":
    main()
