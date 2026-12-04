"""
Copy of "chlorosis_3class_labeling" RETRAINED with Gissel's corrections
(plants 01-04, 15 photos).

SAME MODEL as the original folder, without changing anything in it:
  contour  v3 (HistGradientBoosting) -> tuned SAM 2.1 Hiera B+
           (frozen encoder, decoder + prompt encoder, 512 px crops,
           BCE + Dice, 1500 steps, tiled inference with TTA)
  colour   chlorosis_3class_labeling/label_chlorosis.py with the SAME method
           used to make the masks of the original folder (--method original:
           read from outputs_before_retraining/metrics_summary.csv; those
           masks, which Gissel started from, are "ranges": HSV pixel by
           pixel, brown H<22, yellow 22-35, green >=35). With ranges_kmeans
           (the default value of label_chlorosis.py) the yellow moves:
           yellow IoU vs Gissel 76.9 instead of ~99.
           The K-means palette (only for the comparison column) is the
           original one already fitted (--palette original).

What changes is what the contour is trained with: before, SAM learned from
the 9 manual masks in "plant_dataset" (plants 01-03); now it learns from
Gissel's 15 corrections of plants 01-04 (their plant/background contour;
class 3 is not lost because training uses 0/1 derived from the correction).

Steps (the "all" command runs the three):
  train     corrections -> 0/1 contours -> retrained v3 + SAM
            -> outputs/models (with leave-one-plant-out cross-validation)
  contours  contour of the 32 photos -> outputs/sam_contours
            (corrected photos: the contour of the correction; rest: new v3+SAM)
  label     label_chlorosis.py (unmodified) on those contours
            -> outputs/masks_3class, panels, zoom, histograms, metrics.
            Afterwards: the 15 corrected photos keep Gissel's correction
            copied identically (what was labelled is not changed) and the
            model's accuracy against them is measured.

Only READS: plant_dataset, outputs_before_retraining (a copy of the outputs
of chlorosis_3class_labeling, where the corrections come from) and the
project scripts. Only WRITES to outputs/ in this folder.

To open/correct the resulting masks with the labeler:
    python chlorosis_3class_labeling/sam_cacao_labeler_3class.py \
        --masks chlorosis_3class_retrained/outputs/masks_3class --annotator NAME

Usage (from the cacao_seedlings_models folder):
    python chlorosis_3class_retrained/retrain_3class.py all
    (with --retrain the training is repeated even if the model already exists)
"""
import os
import sys
import csv
import glob
import json
import time
import shutil
import argparse
import importlib.util

sys.dont_write_bytecode = True
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import leaf_autolabel_v3 as h  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "label_chlorosis", os.path.join(ROOT, "chlorosis_3class_labeling", "label_chlorosis.py"))
EC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EC)
RC = EC.RC

DATASET = os.path.join(ROOT, "plant_dataset")
PREV = os.path.join(HERE, "outputs_before_retraining")
PREV_MASKS = os.path.join(PREV, "masks_3class")
OUT = os.path.join(HERE, "outputs")
MODELS = os.path.join(OUT, "models")
CONTOURS = os.path.join(OUT, "sam_contours")
MASKS = os.path.join(OUT, "masks_3class")
OLD_SAM = os.path.join(ROOT, "leaf_autolabel_sam_trial")
ANNOTATOR = "Gissel"
SAM_MODEL_FILENAME = "sam2_leaves_tuned.pt"     # = leaf_autolabel_sam.S.MODEL_FILENAME (without importing torch)
GREEN, BROWN, YELLOW = EC.GREEN, EC.BROWN, EC.YELLOW
NAMES = {GREEN: "green", BROWN: "brown", YELLOW: "yellow"}


def check_out(path):
    o = os.path.normcase(os.path.abspath(path))
    if not o.startswith(os.path.normcase(os.path.abspath(OUT))):
        raise SystemExit(f"[!] Writing is only allowed inside {OUT}")


def mask_name(fname):
    return os.path.splitext(fname)[0] + "_mask.tif"


def corrections():
    """{mask_file: path} of Gissel's corrections (copy in outputs_before_retraining)."""
    return {os.path.basename(p): p for p in sorted(glob.glob(
        os.path.join(PREV_MASKS, "plant_*", "dataset", "annotators", ANNOTATOR, "masks", "*_mask.tif")))}


def photos():
    """(plant, visit, photo, photo path) of the 32 photos."""
    out = []
    for ip in sorted(glob.glob(os.path.join(DATASET, "plant_*", "visit_*", "*.JPG"))):
        out.append((os.path.basename(os.path.dirname(os.path.dirname(ip))), os.path.basename(os.path.dirname(ip)),
                    os.path.basename(ip), ip))
    return out


# ==========================================
# 1. TRAIN (same model, data = corrections)
# ==========================================

def cmd_train(a):
    import leaf_autolabel_sam as sam
    corr = corrections()
    if not corr:
        raise SystemExit(f"[!] There are no corrections by {ANNOTATOR} in {PREV_MASKS}")
    cdir = os.path.join(MODELS, "training_contours")
    check_out(cdir)
    paths = {}
    for name, p in corr.items():
        plant = p.split(os.sep)[-6]
        os.makedirs(os.path.join(cdir, plant), exist_ok=True)
        out = os.path.join(cdir, plant, name)
        img_path = glob.glob(os.path.join(DATASET, plant, "visit_*", name.replace("_mask.tif", ".JPG")))[0]
        _, profile = RC.read_image(img_path)
        RC.save_mask((RC.read_mask(p) > 0).astype(np.uint8), out, profile)
        paths[name] = out
    print(f"[*] {len(paths)} corrections by {ANNOTATOR} ({', '.join(sorted({p.split(os.sep)[-6] for p in corr.values()}))})"
          f" -> 0/1 contours in {cdir}")

    original_scan = h.scan_dataset

    def labeled_scan(root):
        items = original_scan(root)
        for it in items:
            it["manual_mask"] = paths.get(mask_name(it["file"]))   # only the corrected ones
        return items

    h.scan_dataset = labeled_scan
    try:
        sam.command_train(argparse.Namespace(dataset=DATASET, output=MODELS, steps=a.steps, jobs=a.jobs))
    finally:
        h.scan_dataset = original_scan


# ==========================================
# 2. CONTOURS OF THE 32 PHOTOS
# ==========================================

def cmd_contours(a):
    import joblib
    import torch
    import leaf_autolabel_sam as sam
    for p in (os.path.join(MODELS, h.C.MODEL_FILENAME), os.path.join(MODELS, sam.S.MODEL_FILENAME)):
        if not os.path.exists(p):
            raise SystemExit(f"[!] Missing {p}: run 'train' first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3 = joblib.load(os.path.join(MODELS, h.C.MODEL_FILENAME))
    model = sam.load_tuned(os.path.join(MODELS, sam.S.MODEL_FILENAME), device) if device.type == "cuda" else None
    if model is None:
        print("[!] No GPU: the contour is made with v3 only.")
    corr = corrections()
    rows = []
    for plant, visit, fname, ip in photos():
        t0 = time.time()
        d = os.path.join(CONTOURS, plant, "dataset", "masks")
        check_out(d)
        os.makedirs(d, exist_ok=True)
        img, profile = RC.read_image(ip)
        cp = corr.get(mask_name(fname))
        if cp:
            pm = RC.read_mask(cp) > 0
            origin = "correction"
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
            origin = "sam"
        RC.save_mask(pm.astype(np.uint8), os.path.join(d, mask_name(fname)), profile)
        prev_p = os.path.join(PREV_MASKS, plant, "dataset", "masks", mask_name(fname))
        prev = RC.read_mask(prev_p) > 0
        change = 100.0 * np.count_nonzero(prev ^ pm) / max(np.count_nonzero(prev), 1)
        rows.append({"plant": plant, "visit": visit, "file": fname, "contour": origin,
                     "contour_change_vs_previous_pct": round(change, 2), "seconds": round(time.time() - t0, 1)})
        print(f"[+] {plant} {visit[6:]} {origin:10s} contour change vs previous {change:5.2f}% | "
              f"{rows[-1]['seconds']} s", flush=True)
    with open(os.path.join(CONTOURS, "contours.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ==========================================
# 3. LABEL (label_chlorosis.py unchanged)
# ==========================================

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def cmd_label(a):
    corr = corrections()
    if not os.path.isdir(CONTOURS):
        raise SystemExit("[!] Missing outputs/sam_contours: run 'contours' first.")

    def collect(dataset, auto_dir):
        out = []
        for plant, visit, fname, ip in photos():
            mp = os.path.join(auto_dir, plant, "dataset", "masks", mask_name(fname))
            if os.path.exists(mp):
                out.append((plant, visit, fname, ip, mp, "correction" if mask_name(fname) in corr else "sam"))
        return out

    RC.collect = collect                         # in memory only: where the contour comes from
    if a.palette == "original":
        # SAME colour model: the already fitted K-means palette of the original folder (not refitted;
        # refitting it with slightly different contours moves the centres and relocates the yellow)
        with open(os.path.join(PREV, "kmeans_hsv_palette.json")) as f:
            pal = json.load(f)
        inv = {v: k for k, v in EC.TYPE_NAMES.items()}
        centers = np.array([p["centroid_a_b_Lweighted"] for p in pal["colors"]], np.float32)
        types = np.array([inv[p["class"]] for p in pal["colors"]])
        EC.global_palette = lambda records, edited_path=None: (centers, types, False)
        print("[*] K-means palette: the ORIGINAL one of the copied folder (outputs_before_retraining)")
    method = a.method
    if method == "original":                     # the method used to make the masks of the original folder
        with open(os.path.join(PREV, "metrics_summary.csv"), newline="") as f:
            method = next(csv.DictReader(f))["method"]
    print(f"[*] Colour method: {method}")
    argv = sys.argv
    sys.argv = ["label_chlorosis.py", "--dataset", DATASET, "--auto", CONTOURS, "--output", OUT,
                "--method", method]
    try:
        EC.main()
    finally:
        sys.argv = argv

    # --- the corrected photos keep the correction; the model is measured against it ---
    csv_path = os.path.join(OUT, "metrics_summary.csv")
    with open(csv_path, newline="") as f:
        rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]
    contour_info = {}
    with open(os.path.join(CONTOURS, "contours.csv"), newline="") as f:
        for r in csv.DictReader(f):
            contour_info[r["file"]] = r
    EC.RC.C.CLASS_RGB = EC.C.CLASS_RGB
    evals, cm_total = [], np.zeros((4, 4), np.int64)
    pdir = os.path.join(OUT, "comparison_panels")
    os.makedirs(pdir, exist_ok=True)
    for row in rows:
        plant, fname = row["plant"], row["file"]
        base = os.path.splitext(fname)[0]
        root = os.path.join(MASKS, plant, "dataset")
        mp = os.path.join(root, "masks", mask_name(fname))
        model_full = RC.read_mask(mp)
        ip = glob.glob(os.path.join(DATASET, plant, "visit_*", fname))[0]
        img, _ = RC.read_image(ip)
        cp = corr.get(mask_name(fname))
        row["contour_change_vs_previous_pct"] = _num(contour_info[fname]["contour_change_vs_previous_pct"])
        for cls, n in NAMES.items():
            row[f"pct_{n}_model"] = row[f"pct_{n}"]
        if cp:
            gt = RC.read_mask(cp)
            pm = gt > 0
            cm = np.zeros((4, 4), np.int64)
            np.add.at(cm, (model_full[pm].ravel(), gt[pm].ravel()), 1)
            cm_total += cm
            ev = {"plant": plant, "visit": row["visit"], "file": fname,
                  "accuracy_pct": round(100.0 * np.trace(cm) / max(cm.sum(), 1), 2)}
            ious = []
            for cls, n in NAMES.items():
                inter, uni = cm[cls, cls], cm[cls, :].sum() + cm[:, cls].sum() - cm[cls, cls]
                iou = 100.0 * inter / uni if uni else float("nan")
                ev[f"iou_{n}"] = round(iou, 2) if uni else ""
                if uni:
                    ious.append(iou)
                ev[f"pct_{n}_model"] = row[f"pct_{n}"]
            ev["mean_iou"] = round(float(np.mean(ious)), 2)
            for cls, n in NAMES.items():
                ev[f"pct_{n}_{ANNOTATOR.lower()}"] = round(100.0 * np.count_nonzero(gt == cls) / max(pm.sum(), 1), 2)
            evals.append(ev)
            shutil.copyfile(cp, mp)                                   # identical to the correction
            RC.save_overlay(img, gt, os.path.join(root, "overlays", base + "_overlay.jpg"))
            col = EC.plant_color(img, pm)
            y0, y1, x0, x1 = col["box"]
            row.update(EC.metrics(col, gt[y0:y1, x0:x1], img.shape))
            row["mask_origin"] = f"correction by {ANNOTATOR} (copied identically)"
            final = gt
        else:
            row["mask_origin"] = f"automatic (retrained v3+SAM + {method})"
            final = model_full
        # panel: photo | final | previous (original folder)
        old = RC.read_mask(os.path.join(PREV_MASKS, plant, "dataset", "masks", mask_name(fname)))
        row["contour_change_vs_previous_pct"] = round(       # on the final mask (already without marker)
            100.0 * np.count_nonzero((final > 0) ^ (old > 0)) / max(np.count_nonzero(old), 1), 2)
        ys, xs = np.nonzero((final > 0) | (old > 0))
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = img[y0:y1, x0:x1]
        s = 420 / float(crop.shape[1])
        size = (420, max(1, int(crop.shape[0] * s)))
        b = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        rs = lambda m: cv2.resize(m[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST)
        tiles = [RC.label_tile(b.copy(), "photo"),
                 RC.label_tile(EC.tint(b, rs(final), 0.6), "correction" if cp else "retrained"),
                 RC.label_tile(EC.tint(b, rs(model_full), 0.6), "model") if cp else None,
                 RC.label_tile(EC.tint(b, rs(old), 0.6), "previous")]
        cv2.imwrite(os.path.join(pdir, f"{plant}_{base}.jpg"),
                    cv2.cvtColor(np.hstack([t for t in tiles if t is not None]), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    # labeler metadata and corrections: identical copy so that the labeler can open them here
    for p in sorted(glob.glob(os.path.join(PREV_MASKS, "plant_*"))):
        plant = os.path.basename(p)
        src_ann = os.path.join(p, "dataset", "annotators")
        if os.path.isdir(src_ann):
            shutil.copytree(src_ann, os.path.join(MASKS, plant, "dataset", "annotators"), dirs_exist_ok=True)
        if os.path.isdir(os.path.join(p, "metadata")):
            shutil.copytree(os.path.join(p, "metadata"), os.path.join(MASKS, plant, "metadata"), dirs_exist_ok=True)

    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    EC.series_figure(rows, os.path.join(OUT, "composition_per_visit.png"))

    tot = {"plant": "TOTAL", "visit": "", "file": f"{len(evals)} photos",
           "accuracy_pct": round(100.0 * np.trace(cm_total) / cm_total.sum(), 2)}
    ious = []
    for cls, n in NAMES.items():
        uni = cm_total[cls, :].sum() + cm_total[:, cls].sum() - cm_total[cls, cls]
        ious.append(100.0 * cm_total[cls, cls] / uni)
        tot[f"iou_{n}"] = round(ious[-1], 2)
    tot["mean_iou"] = round(float(np.mean([e["mean_iou"] for e in evals])), 2)
    with open(os.path.join(OUT, "evaluation_vs_corrections.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(evals[0].keys()))
        w.writeheader()
        w.writerows(evals + [tot])
    print(f"\n[*] Model vs corrections by {ANNOTATOR} (colour, inside the corrected contour): "
          f"accuracy {tot['accuracy_pct']}% | IoU green {tot['iou_green']} brown {tot['iou_brown']} "
          f"yellow {tot['iou_yellow']} | mean IoU per photo {tot['mean_iou']}")
    print(f"[OK] Masks in {MASKS} ({len(evals)} corrected copied identically + {len(rows) - len(evals)} automatic)")


def main():
    ap = argparse.ArgumentParser(description="3-class chlorosis retrained with the corrections of plants 01-04")
    ap.add_argument("command", choices=("train", "contours", "label", "all"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--jobs", type=int, default=h.C.WORKERS)
    ap.add_argument("--retrain", action="store_true", help="with 'all', retrain even if the model already exists")
    ap.add_argument("--palette", choices=("original", "new"), default="original",
                    help="original: K-means palette already fitted in the original folder (same model); "
                         "new: refit it with the new contours")
    ap.add_argument("--method", choices=("original",) + EC.METHODS, default="original",
                    help="original: the same method used to make the masks of the original folder")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.command in ("train", "all"):
        if a.command == "all" and not a.retrain and os.path.exists(os.path.join(MODELS, SAM_MODEL_FILENAME)):
            print("[*] Model already trained (use --retrain to repeat)")
        else:
            cmd_train(a)
    if a.command in ("contours", "all"):
        cmd_contours(a)
    if a.command in ("label", "all"):
        cmd_label(a)


if __name__ == "__main__":
    main()
