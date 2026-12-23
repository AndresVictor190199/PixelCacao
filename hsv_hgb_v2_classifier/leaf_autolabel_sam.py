"""
Refinement with a fine-tuned SAM 2 for cacao leaves.

Builds on leaf_autolabel_v3.py (which gives a coarse plant mask with
gradient boosting) and TEACHES SAM 2 to refine it with the manual masks
that already exist. The manual masks and the photos are only READ.

How SAM learns:
  - The SAM 2 image encoder (Hiera B+) stays frozen; the prompt encoder and
    the mask decoder are tuned (~4 M parameters).
  - Examples: 512 px crops of the labelled photos (centred mostly on the
    plant border, with rotations, flips, scale and a little colour). SAM
    sees them at 1024 px (x2), so it works at half the resolution of the
    original photo, twice as fine as the v3 analysis scale.
  - Prompt: box = whole crop + dense mask = v3 probability (out of fold:
    from a v3 model that did not see that plant), sometimes degraded on
    purpose so that SAM learns to correct errors.
  - Target: the manual mask (BCE + Dice).

Evaluation: nested leave-one-tray-out cross-validation. The inner folds
supply SAM training prompts and tune thresholds. For each outer tray SAM is
tuned without its photos and these are compared on them:
  v3 | untuned SAM 2 (same prompts) | tuned SAM 2
with IoU, precision, recall and boundary F (border within <= 3 px of the manual one).

The green (1) / brown (2) classes are split as in leaf_autolabel_v3 (Lab hue)
on the refined mask. Output format = the SAM labeler (sam_cacao_labeler_3class.py).

SAM 2.1 base checkpoint (not versioned), first one found:
  1. the path in the SAM2_CHECKPOINT environment variable
  2. hsv_hgb_v2_classifier/models/sam2.1_hiera_base_plus.pt
  3. <repo>/models/sam2.1_hiera_base_plus.pt (see docs/DATA_MANIFEST.md)

In hsv_hgb_v2_classifier, autolabel_color_hsv_v2.py imports this module
(contour refinement, and training with --retrain).

Standalone usage (from the hsv_hgb_v2_classifier folder):
  python leaf_autolabel_sam.py train --output outputs/leaf_autolabel_sam
  python leaf_autolabel_sam.py label --output outputs/leaf_autolabel_sam
"""

import os
import sys
import csv
import json
import time
import argparse
import traceback

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import leaf_autolabel_v3 as h  # noqa: E402


def _find_checkpoint():
    candidates = [os.environ.get("SAM2_CHECKPOINT", ""),
                  os.path.join(HERE, "models", "sam2.1_hiera_base_plus.pt"),
                  os.path.join(REPO_ROOT, "models", "sam2.1_hiera_base_plus.pt")]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return candidates[1]


CHECKPOINT = _find_checkpoint()
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"


class S:
    CROP = 512                  # original-photo px per crop
    SAM_SIDE = 1024             # SAM input
    LOWRES = 256                # SAM output / mask_input
    STEPS = 1500
    BATCH = 8
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    EDGE_FRACTION = 0.7         # crops centred on the plant border
    SCALE_JITTER = (0.8, 1.25)
    PROMPT_DEGRADE_P = 0.35     # prompts degraded on purpose
    LOGIT_CLIP = 8.0
    STRIDE = 384                # overlap between crops at inference
    REGION_MARGIN = 160         # px around the coarse mask
    MIN_COMPONENT = 640         # original-photo px
    MAX_HOLE = 400
    BOUNDARY_TOL = 3
    SEED = 0
    MODEL_FILENAME = "sam2_leaves_tuned.pt"
    REPORT_FILENAME = "autolabel_report_sam.csv"


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ==========================================
# 1. SAM 2
# ==========================================

def build_sam(device):
    from sam2.build_sam import build_sam2
    if not os.path.exists(CHECKPOINT):
        raise SystemExit(f"[!] SAM 2 checkpoint not found: {CHECKPOINT}")
    return build_sam2(MODEL_CONFIG, CHECKPOINT, device=device)


def trainable_params(model):
    return list(model.sam_mask_decoder.parameters()) + list(model.sam_prompt_encoder.parameters())


def set_trainable(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in trainable_params(model):
        p.requires_grad_(True)


@torch.no_grad()
def encode(model, crops_u8, device):
    """crops_u8: tensor (B, H, W, 3) uint8 -> SAM 2 features (frozen)."""
    x = crops_u8.to(device).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(S.SAM_SIDE, S.SAM_SIDE), mode="bilinear", align_corners=False)
    x = (x - MEAN.to(device)) / STD.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.forward_image(x)
        _, feats, _, _ = model._prepare_backbone_features(out)
    if model.directly_add_no_mem_embed:
        feats[-1] = feats[-1] + model.no_mem_embed
    b = x.shape[0]
    sizes = [(256, 256), (128, 128), (64, 64)]
    feats = [f.permute(1, 2, 0).reshape(b, -1, *s).float()
             for f, s in zip(feats[::-1], sizes[::-1])][::-1]
    return feats[-1], feats[:-1]


def decode(model, embed, high_res, mask_logits_256):
    """Prompt: box = whole crop + dense mask. Returns logits (B,1,256,256)."""
    b = embed.shape[0]
    dev = embed.device
    box = torch.tensor([[0.0, 0.0], [S.SAM_SIDE - 1.0, S.SAM_SIDE - 1.0]], device=dev)
    coords = box.unsqueeze(0).repeat(b, 1, 1)
    labels = torch.tensor([[2, 3]], dtype=torch.int, device=dev).repeat(b, 1)
    sparse, dense = model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=mask_logits_256)
    low, _, _, _ = model.sam_mask_decoder(
        image_embeddings=embed, image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=False, repeat_image=False, high_res_features=high_res)
    return low


def prob_to_logits(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.clip(np.log(p / (1 - p)), -S.LOGIT_CLIP, S.LOGIT_CLIP).astype(np.float32)


# ==========================================
# 2. v3 (coarse mask) out of fold
# ==========================================

def v3_oof(items, workers):
    """v3 probability for each labelled photo, from a model that did not see its plant."""
    if len({it["file"] for it in items}) != len(items):
        raise ValueError("Duplicate labelled filenames would overwrite fold records")
    if len({it["plant"] for it in items}) < 3:
        raise ValueError("Nested validation needs at least three labelled trays")
    samples = {}
    for name, out in h._run_pool(h._sample_job, list(enumerate(items)), workers):
        if not isinstance(out, tuple):
            raise ValueError(f"Could not sample {name}: {out}")
        samples[name] = out
    records = {}
    for it in items:
        img, gt, small, gt_small = h.load_pair_small(it["path"], it["manual_mask"])
        records[it["file"]] = dict(item=it, img=img, gt=gt, small=small,
                                   gt_small=gt_small, valid=h.valid_area(small))
    return crossfit(records, samples), samples


def crossfit(records, samples):
    """Only records in this partition may contribute samples to a fit."""
    out = {}
    for plant in sorted({r["item"]["plant"] for r in records.values()}):
        model = h.fit_model([samples[name] for name, r in records.items()
                             if r["item"]["plant"] != plant])
        for name, r in records.items():
            if r["item"]["plant"] == plant:
                pr, guide, _ = h.predict_prob(model, r["small"], r["valid"])
                out[name] = dict(r, pr=pr, guide=guide)
    return out


def calibrate(res):
    # v3 hysteresis thresholds (same as leaf_autolabel_v3)
    best, best_score = (h.C.DEFAULT_HIGH, h.C.DEFAULT_LOW), -1
    for th, tl in h.grid():
        tp = fp = fn = 0
        for r in res.values():
            a, b, c = h.prf(h.clean_topology(h.hysteresis(r["pr"], tl, th)), r["gt_small"])
            tp, fp, fn = tp + a, fp + b, fn + c
        sc = tp / max(tp + fp + fn, 1)
        if sc > best_score:
            best, best_score = (th, tl), sc
    return best


def full_prompt(r):
    return dict(r, pr_full=cv2.resize(r["pr"], r["img"].shape[1::-1],
                                      interpolation=cv2.INTER_LINEAR))


def nested_fold(res, samples, plant):
    # The outer probabilities were computed without this tray. Recompute
    # every training prompt without either the outer or its own inner tray.
    inner = crossfit({k: r for k, r in res.items() if r["item"]["plant"] != plant}, samples)
    thresholds = calibrate(inner)
    train = [full_prompt(r) for r in inner.values()]
    test = []
    for r in res.values():
        if r["item"]["plant"] == plant:
            coarse = v3_full_mask(r["pr"], r["guide"], r["valid"], r["img"].shape[:2], thresholds)
            test.append(dict(full_prompt(r), v3=coarse))
    return train, test, thresholds


def v3_full_mask(pr, guide, valid, hw, thr):
    hgt, wid = hw
    m = h.upsample_mask(h.clean_topology(h.hysteresis(pr, thr[1], thr[0])), guide, wid, hgt)
    return m & (cv2.resize(valid.astype(np.uint8), (wid, hgt), interpolation=cv2.INTER_NEAREST) > 0)


# ==========================================
# 3. SAM TRAINING
# ==========================================

def degrade(p, rng):
    """Worsened prompt: blur, erosion/dilation or noise."""
    k = rng.integers(0, 3)
    if k == 0:
        p = cv2.GaussianBlur(p, (0, 0), rng.uniform(2, 8))
    elif k == 1:
        m = (p > 0.5).astype(np.uint8)
        r = int(rng.integers(3, 15)) | 1
        m = cv2.dilate(m, h._ellipse(r)) if rng.random() < 0.5 else cv2.erode(m, h._ellipse(r))
        p = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)
    else:
        noise = cv2.resize(rng.normal(0, 0.35, (16, 16)).astype(np.float32), p.shape[::-1])
        p = np.clip(p + noise, 0, 1)
    return p


def make_sampler(records, rng):
    """Generator of (uint8 crop, 256 prompt, 512 target)."""
    prep = []
    for r in records:
        gt8 = r["gt"].astype(np.uint8)
        edge = cv2.morphologyEx(gt8, cv2.MORPH_GRADIENT, h._ellipse(5)) > 0
        ey, ex = np.nonzero(edge[::4, ::4])
        ys, xs = np.nonzero(gt8[::8, ::8])
        prep.append((r, ey * 4, ex * 4, ys.min() * 8, ys.max() * 8, xs.min() * 8, xs.max() * 8))

    def sample():
        r, ey, ex, y0, y1, x0, x1 = prep[rng.integers(len(prep))]
        H, W = r["gt"].shape
        size = int(S.CROP * rng.uniform(*S.SCALE_JITTER))
        if rng.random() < S.EDGE_FRACTION:
            j = rng.integers(len(ey))
            cy, cx = ey[j], ex[j]
        else:
            cy = rng.integers(max(0, y0 - 200), min(H, y1 + 200))
            cx = rng.integers(max(0, x0 - 200), min(W, x1 + 200))
        cy += int(rng.integers(-size // 3, size // 3 + 1))
        cx += int(rng.integers(-size // 3, size // 3 + 1))
        ty = int(np.clip(cy - size // 2, 0, H - size))
        tx = int(np.clip(cx - size // 2, 0, W - size))
        img = r["img"][ty:ty + size, tx:tx + size]
        gt = r["gt"][ty:ty + size, tx:tx + size].astype(np.uint8)
        pr = r["pr_full"][ty:ty + size, tx:tx + size]
        img = cv2.resize(img, (S.CROP, S.CROP), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(gt, (S.CROP, S.CROP), interpolation=cv2.INTER_NEAREST)
        pr = cv2.resize(pr, (S.LOWRES, S.LOWRES), interpolation=cv2.INTER_AREA)
        if rng.random() < S.PROMPT_DEGRADE_P:
            pr = degrade(pr, rng)
        # Rotations and flips (the same for photo, prompt and target)
        k = int(rng.integers(4))
        flip = rng.random() < 0.5
        img, gt, pr = (np.rot90(a, k) for a in (img, gt, pr))
        if flip:
            img, gt, pr = img[:, ::-1], gt[:, ::-1], pr[:, ::-1]
        # Mild brightness / contrast (hue untouched: the hue decides green / brown)
        img = np.clip(img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12), 0, 255)
        return (np.ascontiguousarray(img.astype(np.uint8)), prob_to_logits(np.ascontiguousarray(pr)),
                np.ascontiguousarray(gt))

    return sample


def train_sam(records, device, steps, log_prefix=""):
    torch.manual_seed(S.SEED)
    rng = np.random.default_rng(S.SEED)
    model = build_sam(device)
    model.eval()
    set_trainable(model)
    params = trainable_params(model)
    opt = torch.optim.AdamW(params, lr=S.LR, weight_decay=S.WEIGHT_DECAY)
    warm = max(1, min(50, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (
        1 + np.cos(np.pi * min(1.0, max(0, s - warm) / max(1, steps - warm)))))
    sample = make_sampler(records, rng)
    t0 = time.time()
    run = []
    for step in range(steps):
        batch = [sample() for _ in range(S.BATCH)]
        crops = torch.from_numpy(np.stack([b[0] for b in batch]))
        prompt = torch.from_numpy(np.stack([b[1] for b in batch]))[:, None].to(device)
        target = torch.from_numpy(np.stack([b[2] for b in batch]))[:, None].float().to(device)
        embed, high = encode(model, crops, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            low = decode(model, embed, high, prompt)
        logits = F.interpolate(low.float(), size=(S.CROP, S.CROP), mode="bilinear", align_corners=False)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        dice = 1 - (2 * (p * target).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
        loss = bce + dice.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run.append(loss.item())
        if (step + 1) % 250 == 0 or step + 1 == steps:
            print(f"    {log_prefix}step {step + 1}/{steps} | loss {np.mean(run[-250:]):.4f} | "
                  f"{time.time() - t0:.0f} s", flush=True)
    return model


# ==========================================
# 4. TILED INFERENCE
# ==========================================

def _window(n):
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w).astype(np.float32) + 1e-3


@torch.no_grad()
def refine(model, img, pr_full, coarse, valid_full, device, tta=True):
    """Plant mask refined by SAM over the region of the coarse mask."""
    H, W = coarse.shape
    out = np.zeros((H, W), dtype=bool)
    if not coarse.any():
        return out
    ys, xs = np.nonzero(coarse[::4, ::4])
    m = S.REGION_MARGIN
    y0, y1 = max(0, ys.min() * 4 - m), min(H, ys.max() * 4 + m)
    x0, x1 = max(0, xs.min() * 4 - m), min(W, xs.max() * 4 + m)
    if y1 - y0 < S.CROP:
        y0 = max(0, min(y0, H - S.CROP)); y1 = min(H, y0 + S.CROP)
    if x1 - x0 < S.CROP:
        x0 = max(0, min(x0, W - S.CROP)); x1 = min(W, x0 + S.CROP)

    def starts(a, b):
        s = list(range(a, max(a, b - S.CROP) + 1, S.STRIDE))
        if s[-1] + S.CROP < b:
            s.append(b - S.CROP)
        return s

    tiles = [(ty, tx) for ty in starts(y0, y1) for tx in starts(x0, x1)]
    acc = np.zeros((y1 - y0, x1 - x0), np.float32)
    wsum = np.zeros_like(acc)
    win = _window(S.CROP)
    variants = [(0, False), (0, True)] if tta else [(0, False)]
    for i in range(0, len(tiles), S.BATCH):
        chunk = tiles[i:i + S.BATCH]
        for k, flip in variants:
            crops, prompts = [], []
            for ty, tx in chunk:
                c = img[ty:ty + S.CROP, tx:tx + S.CROP]
                p = cv2.resize(pr_full[ty:ty + S.CROP, tx:tx + S.CROP], (S.LOWRES, S.LOWRES),
                               interpolation=cv2.INTER_AREA)
                if flip:
                    c, p = c[:, ::-1], p[:, ::-1]
                crops.append(np.ascontiguousarray(c))
                prompts.append(prob_to_logits(np.ascontiguousarray(p)))
            embed, high = encode(model, torch.from_numpy(np.stack(crops)), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                low = decode(model, embed, high, torch.from_numpy(np.stack(prompts))[:, None].to(device))
            logit = F.interpolate(low.float(), size=(S.CROP, S.CROP), mode="bilinear",
                                  align_corners=False)[:, 0].cpu().numpy()
            for (ty, tx), lg in zip(chunk, logit):
                if flip:
                    lg = lg[:, ::-1]
                acc[ty - y0:ty - y0 + S.CROP, tx - x0:tx - x0 + S.CROP] += lg * win
                wsum[ty - y0:ty - y0 + S.CROP, tx - x0:tx - x0 + S.CROP] += win
    out[y0:y1, x0:x1] = (acc / np.maximum(wsum, 1e-6)) > 0
    out &= valid_full
    return clean_full(out)


def clean_full(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= S.MIN_COMPONENT
    keep[0] = False
    return h.fill_small_holes(keep[lab], S.MAX_HOLE)


# ==========================================
# 5. METRICS
# ==========================================

def boundary_counts(pred, gt, tol=S.BOUNDARY_TOL):
    """(pred border near the manual one, pred border, manual border near pred, manual border)."""
    def edge(m):
        m8 = m.astype(np.uint8)
        return (m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))) > 0
    ep, eg = edge(pred), edge(gt)
    dg = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 3)
    return (int(np.count_nonzero(ep & (dg <= tol))), int(np.count_nonzero(ep)),
            int(np.count_nonzero(eg & (dp <= tol))), int(np.count_nonzero(eg)))


def metrics(pred, gt):
    tp, fp, fn = h.prf(pred, gt)
    b = boundary_counts(pred, gt)
    return np.array([tp, fp, fn, *b], dtype=np.int64)


def summarize(c):
    tp, fp, fn, bp_ok, bp, bg_ok, bg = (float(v) for v in c)
    bpr, brc = bp_ok / max(bp, 1), bg_ok / max(bg, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "f_boundary": 2 * bpr * brc / max(bpr + brc, 1e-9)}


# ==========================================
# 6. COMMAND: TRAIN
# ==========================================

def command_train(args):
    h.check_output(args.dataset, args.output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("[!] A GPU (CUDA) is required to fine-tune SAM 2.")
    os.makedirs(args.output, exist_ok=True)
    items = [it for it in h.scan_dataset(args.dataset) if it["manual_mask"]]
    print(f"[*] {len(items)} hand-labelled photos (read only)")

    print("[*] Step 1/3: out-of-fold coarse v3 mask...")
    res, samples = v3_oof(items, args.jobs)
    plants = sorted({r["item"]["plant"] for r in res.values()})

    eval_dir = os.path.join(args.output, "cv_evaluation")
    pdir = os.path.join(eval_dir, "panels")
    os.makedirs(pdir, exist_ok=True)
    print(f"[*] Step 2/3: nested leave-one-tray-out cross-validation ({len(plants)} folds, "
          f"{args.steps} steps each)...")
    base = build_sam(device).eval()
    totals = {k: np.zeros(7, np.int64) for k in ("v3", "sam_untuned", "sam_tuned")}
    rows, fold_thresholds = [], {}
    for plant in plants:
        train, test, fold_thresholds[plant] = nested_fold(res, samples, plant)
        model = train_sam(train, device, args.steps, log_prefix=f"[{plant}] ").eval()
        for r in test:
            vfull = cv2.resize(r["valid"].astype(np.uint8), r["gt"].shape[::-1],
                               interpolation=cv2.INTER_NEAREST) > 0
            preds = {"v3": r["v3"],
                     "sam_untuned": refine(base, r["img"], r["pr_full"], r["v3"], vfull, device),
                     "sam_tuned": refine(model, r["img"], r["pr_full"], r["v3"], vfull, device)}
            row = {"plant": plant, "file": r["item"]["file"]}
            for k, pm in preds.items():
                c = metrics(pm, r["gt"])
                totals[k] += c
                s = summarize(c)
                row[f"iou_{k}"] = round(s["iou"], 4)
                row[f"f_boundary_{k}"] = round(s["f_boundary"], 4)
            rows.append(row)
            labels_v3 = h.split_green_brown(r["img"], preds["v3"])
            labels_sam = h.split_green_brown(r["img"], preds["sam_tuned"])
            h.panel(r["img"], [r["gt"].astype(np.uint8), labels_v3, labels_sam], os.path.join(
                pdir, f"{plant}_{os.path.splitext(r['item']['file'])[0]}_photo_manual_v3_sam.jpg"))
            zoom_panel(r["img"], r["gt"], preds["v3"], preds["sam_tuned"], os.path.join(
                pdir, f"{plant}_{os.path.splitext(r['item']['file'])[0]}_zoom_manual_v3_sam.jpg"))
            print(f"    {plant} {r['item']['file']}: IoU v3 {row['iou_v3']:.3f} | "
                  f"untuned SAM {row['iou_sam_untuned']:.3f} | tuned SAM {row['iou_sam_tuned']:.3f} "
                  f"|| boundary F {row['f_boundary_v3']:.3f} / {row['f_boundary_sam_untuned']:.3f} / "
                  f"{row['f_boundary_sam_tuned']:.3f}", flush=True)
        del model, train, test
        torch.cuda.empty_cache()

    thr = calibrate(res)  # Production only, after all outer predictions are scored.
    summary = {k: summarize(v) for k, v in totals.items()}
    print(f"\n=== Per-plant cross-validation ({len(rows)} photos, full resolution) ===")
    for k, s in summary.items():
        print(f"    {k:16s} IoU {s['iou']:.4f} | precision {s['precision']:.4f} | "
              f"recall {s['recall']:.4f} | boundary F ({S.BOUNDARY_TOL}px) {s['f_boundary']:.4f}")
    with open(os.path.join(eval_dir, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(eval_dir, "summary.json"), "w") as f:
        json.dump({"methods": summary, "photos": len(rows), "steps": args.steps,
                   "protocol": "nested_leave_one_tray_out", "pooling": "pixel_counts",
                   "outer_thresholds_high_low": fold_thresholds, "final_thresholds_high_low": thr}, f, indent=2)

    print("[*] Step 3/3: final v3 and SAM with all the labelled photos...")
    v3_model = h.fit_model(list(samples.values()))
    v3_model["t_high"], v3_model["t_low"] = thr
    model = train_sam([full_prompt(r) for r in res.values()], device, args.steps, log_prefix="[final] ")
    import joblib
    joblib.dump(v3_model, os.path.join(args.output, h.C.MODEL_FILENAME), compress=3)
    torch.save({"sam_mask_decoder": model.sam_mask_decoder.state_dict(),
                "sam_prompt_encoder": model.sam_prompt_encoder.state_dict(),
                "base_checkpoint": CHECKPOINT, "config": MODEL_CONFIG, "steps": args.steps,
                "cv": summary, "date": time.strftime("%Y-%m-%d %H:%M")},
               os.path.join(args.output, S.MODEL_FILENAME))
    print(f"[OK] Models in {args.output} | evaluation in {eval_dir}")


def zoom_panel(img, gt, v3, sam, path, size=700):
    """Crop of the plant border: manual | v3 | SAM (contours)."""
    ys, xs = np.nonzero(gt[::4, ::4])
    if ys.size == 0:
        return
    cy, cx = int(np.median(ys)) * 4, int(np.max(xs)) * 4 - size // 2
    y0 = int(np.clip(cy - size // 2, 0, gt.shape[0] - size))
    x0 = int(np.clip(cx - size // 2, 0, gt.shape[1] - size))
    tiles = []
    for m, col in ((gt, (255, 255, 0)), (v3, (255, 0, 255)), (sam, (0, 255, 255))):
        t = img[y0:y0 + size, x0:x0 + size].copy()
        cnts, _ = cv2.findContours(m[y0:y0 + size, x0:x0 + size].astype(np.uint8),
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cnts, -1, col, 2)
        tiles.append(t)
    cv2.imwrite(path, cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


# ==========================================
# 7. COMMAND: LABEL
# ==========================================

def load_tuned(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_sam(device)
    model.sam_mask_decoder.load_state_dict(ck["sam_mask_decoder"])
    model.sam_prompt_encoder.load_state_dict(ck["sam_prompt_encoder"])
    return model.eval()


def command_label(args):
    import joblib
    h.check_output(args.dataset, args.output)
    device = torch.device("cuda")
    v3_path = os.path.join(args.output, h.C.MODEL_FILENAME)
    sam_path = os.path.join(args.output, S.MODEL_FILENAME)
    for p in (v3_path, sam_path):
        if not os.path.exists(p):
            raise SystemExit(f"[!] Missing {p}: run 'train' first.")
    v3_model = joblib.load(v3_path)
    if args.hue_cut is not None:
        v3_model["hue_cut"] = args.hue_cut
    model = load_tuned(sam_path, device)
    items = h.scan_dataset(args.dataset)
    todo = [it for it in items if not it["manual_mask"]]
    print(f"[*] {len(items)} photos; {len(items) - len(todo)} with a manual mask (left untouched); "
          f"{len(todo)} to label")
    if args.limit:
        todo = todo[:args.limit]

    fields = ["plant", "visit", "file", "pct_plant", "pct_green_in_plant",
              "pct_brown_in_plant", "change_vs_v3_pct", "review", "reason", "seconds"]
    pdir = os.path.join(args.output, "panels")
    os.makedirs(pdir, exist_ok=True)
    flagged = []
    with open(os.path.join(args.output, S.REPORT_FILENAME), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for k, it in enumerate(todo):
            t0 = time.time()
            mdir = os.path.join(args.output, it["plant"], "dataset", "masks")
            odir = os.path.join(args.output, it["plant"], "dataset", "overlays")
            os.makedirs(mdir, exist_ok=True)
            os.makedirs(odir, exist_ok=True)
            mpath = os.path.join(mdir, h.mask_filename(it["file"]))
            if os.path.exists(mpath) and not args.overwrite:
                print(f"[-] Already exists in the output (use --overwrite): {mpath}")
                continue
            try:
                img, profile = h.read_image(it["path"])
                Hh, Ww = img.shape[:2]
                small, _ = h.resize_to_work(img)
                valid = h.valid_area(small)
                pr, guide, unseen = h.predict_prob(v3_model, small, valid)
                coarse = v3_full_mask(pr, guide, valid, (Hh, Ww), (v3_model["t_high"], v3_model["t_low"]))
                pr_full = cv2.resize(pr, (Ww, Hh), interpolation=cv2.INTER_LINEAR)
                vfull = cv2.resize(valid.astype(np.uint8), (Ww, Hh), interpolation=cv2.INTER_NEAREST) > 0
                plant = refine(model, img, pr_full, coarse, vfull, device)
                labels = h.split_green_brown(img, plant, v3_model.get("hue_cut"))
                h.save_mask(labels, mpath, profile)
                h.save_overlay(img, labels, os.path.join(odir, h.overlay_filename(it["file"])))
                h.panel(img, [h.split_green_brown(img, coarse, v3_model.get("hue_cut")), labels],
                        os.path.join(pdir, f"{it['plant']}_{os.path.splitext(it['file'])[0]}_photo_v3_sam.jpg"))
                n_pl = int(np.count_nonzero(labels))
                n_br = int(np.count_nonzero(labels == 2))
                change = 100.0 * np.count_nonzero(plant ^ coarse) / max(np.count_nonzero(coarse), 1)
                st = {"pct_plant": round(100.0 * n_pl / labels.size, 3),
                      "pct_green_in_plant": round(100.0 * (n_pl - n_br) / max(n_pl, 1), 2),
                      "pct_brown_in_plant": round(100.0 * n_br / max(n_pl, 1), 2),
                      "change_vs_v3_pct": round(change, 2)}
                reasons = []
                if st["pct_brown_in_plant"] > 40:
                    reasons.append("a lot of brown: check the green/brown cut")
                if change > 20:
                    reasons.append("SAM changed the v3 mask a lot")
                if float(unseen[pr > 0.5].mean() if (pr > 0.5).any() else 0) > 0.15:
                    reasons.append("colours not seen during training")
                if reasons:
                    flagged.append(f"{it['plant']}/{it['file']}")
                el = time.time() - t0
                writer.writerow({"plant": it["plant"], "visit": it["visit"], "file": it["file"],
                                 **st, "review": "yes" if reasons else "no", "reason": "; ".join(reasons),
                                 "seconds": round(el, 1)})
                fh.flush()
                print(f"[+] {k + 1}/{len(todo)} {it['plant']}/{it['visit']}/{it['file']}: "
                      f"plant {st['pct_plant']:.1f}% | brown {st['pct_brown_in_plant']:.1f}% | "
                      f"change vs v3 {change:.1f}% | {'REVIEW: ' + ', '.join(reasons) if reasons else 'ok'} "
                      f"| {el:.1f}s", flush=True)
            except Exception as e:
                print(f"[!!!] Error in {it['file']}: {e}")
                traceback.print_exc()
    print(f"\n[OK] Masks in {args.output}\\<plant>\\dataset\\masks")
    if flagged:
        print(f"    Review first ({len(flagged)}): {', '.join(flagged)}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tuned SAM 2 to refine the leaf labelling")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--dataset", default=os.path.join(HERE, "plant_dataset"))
    p.add_argument("--output", default=os.path.join(HERE, "outputs", "leaf_autolabel_sam"))
    p.add_argument("--steps", type=int, default=S.STEPS)
    p.add_argument("--jobs", type=int, default=h.C.WORKERS)
    p = sub.add_parser("label")
    p.add_argument("--dataset", default=os.path.join(HERE, "plant_dataset"))
    p.add_argument("--output", default=os.path.join(HERE, "outputs", "leaf_autolabel_sam"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--hue-cut", dest="hue_cut", type=float, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    {"train": command_train, "label": command_label}[args.command](args)


if __name__ == "__main__":
    main()
