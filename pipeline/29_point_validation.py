"""Check private rater returns and score the six original photographs after closure.

Save unopened answer ZIPs in paths.RATING_RETURNS. Until all four archives
arrive, the stage only checks the available submissions. Use --check for QC.

point_rating_times.csv (active time of the three main passes, no answers) is
written as soon as those three returns are verified, also with --check.

point_accuracy.csv scores the seven classifiers of script 24 (the planned
comparison). point_accuracy_decision_rules.csv scores the exploratory rules
of script 30 on the same points, kept apart so that the planned table does
not change.
"""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import importlib.util
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import pandas as pd

import paths


def _import(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s24 = _import(paths.BASE / "24_rgb_severity_classifiers.py", "s24")
PEOPLE = ("Victor", "Gissel", "Sebastian")
LABELS = ("healthy", "chlorotic", "necrotic", "not_leaf", "uncertain")
KEYS = ["point_id", "x", "y"]
SETS = paths.CLASSIFIER_GRID / "pointsets"


def pointsets(group):
    folder = SETS / group
    images = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["images"]
    expected = 150 if group == "heldout" else 60
    if len({img["stem"] for img in images}) != (6 if group == "heldout" else 2):
        raise ValueError(f"Unexpected {group} image list")
    for image in images:
        data = (folder / (image["stem"] + ".csv")).read_bytes().replace(b"\r\n", b"\n")
        points = pd.read_csv(BytesIO(data))
        if (len(points) != expected or points.point_id.duplicated().any()
                or sha256(data).hexdigest() != image["pointset_sha256"]):
            raise ValueError(f"Check point set for {image['stem']}")
        yield image, points


def read_return(path, name, session):
    rows, starts, finishes = [], [], []
    with ZipFile(path) as archive:
        expected = set()
        for group in (["heldout"] if session == "repeat" else ["calibration", "heldout"]):
            for image, points in pointsets(group):
                stem = image["stem"]
                base = f"grid_points/annotations/{group}/{session}/{name}/{stem}"
                expected.update((base + ".csv", base + ".json"))
                meta = json.loads(archive.read(base + ".json"))
                required = dict(annotator=name, session=session, set=group, image=stem,
                                pointset_sha256=image["pointset_sha256"], n_points=len(points),
                                status="submitted", photo=image["photo"])
                if any(meta.get(k) != v for k, v in required.items()):
                    raise ValueError(f"Incorrect or incomplete submission: {base}")
                answers = pd.read_csv(BytesIO(archive.read(base + ".csv")))
                matched = points.merge(answers, on=KEYS, validate="one_to_one")
                if (len(matched) != len(points) or len(answers) != len(points)
                        or not matched.label.isin(LABELS).all()
                        or not np.isfinite(matched.dwell_s).all() or (matched.dwell_s < 0).any()
                        or abs(matched.dwell_s.sum() - float(meta["active_seconds"])) > .1):
                    raise ValueError(f"Invalid labels, coordinates or times: {base}")
                if group == "heldout":
                    start = datetime.fromisoformat(meta["sittings"][0][0])
                    finish = datetime.fromisoformat(meta["submitted_utc"])
                    if not start.tzinfo or not finish.tzinfo or start > finish:
                        raise ValueError(f"Invalid submission times: {base}")
                    starts.append(start)
                    finishes.append(finish)
                    rows.append(matched.assign(image=stem))
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError(f"Unexpected or duplicate files in {path}")
    return pd.concat(rows, ignore_index=True), min(starts), max(finishes)


def rating_times(ratings):
    """Active time of each main pass over the evaluation points. Holds no answer."""
    return pd.DataFrame([dict(rater=name, points=len(ratings[name][0]),
                              active_min=ratings[name][0].dwell_s.sum() / 60,
                              median_s_per_point=ratings[name][0].dwell_s.median(),
                              points_under_1s=int((ratings[name][0].dwell_s < 1).sum()))
                         for name in PEOPLE]).round(3)


def collect(folder):
    result = {}
    sessions = [(name, "main") for name in PEOPLE] + [("Victor", "repeat")]
    for name, session in sessions:
        path = folder / f"answers_{name}_{session}.zip"
        if not path.exists():
            print(f"Awaiting {path.name}")
            continue
        key = name if session == "main" else "repeat"
        result[key] = read_return(path, name, session)
        print(f"Verified {path.name}")
    if set(PEOPLE) <= set(result):
        rating_times(result).to_csv(paths.rgb_drift("tables") / "point_rating_times.csv",
                                    index=False, lineterminator="\n")
    if len(result) != 4:
        return None
    if result["repeat"][1] < result["Victor"][2] + timedelta(days=7):
        raise ValueError("Repeat began less than seven days after the last main image")
    return {key: value[0] for key, value in result.items()}


def design():
    rows = []
    for image, points in pointsets("heldout"):
        stem = image["stem"]
        table = pd.read_csv(paths.CLASSIFIER_GRID / "design" / "heldout" / f"{stem}.design.csv")
        frame = points.merge(table, on=KEYS, validate="one_to_one")
        if len(frame) != len(points) or len(table) != len(points):
            raise ValueError(f"Mismatched sampling design: {stem}")
        sizes = frame.groupby("stratum").size().to_dict()
        if (sizes != image["allocated"] or not frame.N_h_pixels.eq(frame.stratum.map(image["pixels"])).all()
                or not frame.n_h.eq(frame.stratum.map(sizes)).all()):
            raise ValueError(f"Check stratum sizes: {stem}")
        frame["weight"] = frame.N_h_pixels / frame.n_h
        rows.append(frame.assign(image=stem))
    return pd.concat(rows, ignore_index=True)


def agreement(frame):
    """Stratum-weighted observed agreement and chance correction for all five answers."""
    weight = frame.weight.to_numpy()
    pairs = list(combinations(PEOPLE, 2))
    rates = {}
    result = {}
    for person in (*PEOPLE, "repeat"):
        rates[person] = np.array([weight[frame[person] == label].sum() for label in LABELS]) / weight.sum()
        result[f"minutes_{person}"] = frame[f"seconds_{person}"].sum() / 60
        result[f"uncertain_pct_{person}"] = 100 * rates[person][-1]
    values = []
    for first, second in [*pairs, ("Victor", "repeat")]:
        observed = np.average(frame[first].eq(frame[second]), weights=weight)
        chance = rates[first] @ rates[second]
        result[f"cohen_{first}_{second}"] = (observed - chance) / (1 - chance) if chance < 1 else np.nan
        result[f"agreement_{first}_{second}"] = observed
        if second != "repeat":
            values.append(observed)
    margin = np.mean([rates[name] for name in PEOPLE], axis=0)
    chance = margin @ margin
    result["fleiss"] = (np.mean(values) - chance) / (1 - chance) if chance < 1 else np.nan
    for code in ("unresolved", "uncertain"):
        selected = frame.vote == code
        result[code + "_n"] = int(selected.sum())
        result[code + "_pct"] = 100 * np.average(selected, weights=weight)
    return result


def predictions(model, record, points, methods=s24.METHODS):
    _, mask, crop = s24.load_capture(record)
    y0, _, x0, _ = crop["box"]
    y, x = points.y.to_numpy(), points.x.to_numpy()
    inside = mask[y, x] > 0
    pixels = crop["crop"][y[inside] - y0, x[inside] - x0]
    for method in methods:
        prediction = np.full(len(points), "not_leaf", dtype=object)
        prediction[inside] = [s24.CLASS_NAMES[c] for c in model.predict(method, pixels, record["plant"])]
        points[method] = prediction
    return points


def score(frame, method):
    valid = frame.vote.isin(LABELS[:4])
    weight = frame.weight[valid].to_numpy()
    true = frame.vote[valid].to_numpy()
    pred = frame[method][valid].to_numpy()
    result = dict(method=method, points_used=int(valid.sum()))
    for label, classes in (("leaf", LABELS[:3]), ("damaged", LABELS[1:3]),
                           *[(name, (name,)) for name in LABELS[:3]]):
        ref, est = np.isin(true, classes), np.isin(pred, classes)
        intersection = weight[ref & est].sum()
        union = weight[ref | est].sum()
        result[f"iou_{label}"] = intersection / union if union else np.nan
        result[f"f1_{label}"] = 2 * intersection / (union + intersection) if union else np.nan
        if label == "leaf":
            leaf_ref, leaf_est = weight[ref].sum(), weight[est].sum()
        if label == "damaged":
            result["reference_pct"] = 100 * weight[ref].sum() / leaf_ref if leaf_ref else np.nan
            result["estimated_pct"] = 100 * weight[est].sum() / leaf_est if leaf_est else np.nan
            result["error_pp"] = result["estimated_pct"] - result["reference_pct"]
            result["absolute_error_pp"] = abs(result["error_pp"])
    return result


def evaluate(ratings, model, methods=s24.METHODS):
    frame = design()
    for name, answers in ratings.items():
        columns = ["image", *KEYS]
        data = answers[columns + ["label", "dwell_s"]].rename(columns={"label": name, "dwell_s": f"seconds_{name}"})
        frame = frame.merge(data, on=columns, validate="one_to_one")
    if len(frame) != 900:
        raise ValueError("The same 900 points are required from every rater and the repeat")
    frame["vote"] = "unresolved"
    for label in LABELS:
        frame.loc[frame[list(PEOPLE)].eq(label).sum(axis=1) >= 2, "vote"] = label
    photos = {Path(rec["photo"]).stem: rec for rec in s24.photos()}
    scored = [predictions(model, photos[stem], group.copy(), methods) for stem, group in frame.groupby("image")]
    pooled = pd.concat(scored, ignore_index=True)
    agreements, scores = [], []
    for subset in [*scored, pooled]:
        image = subset.image.iloc[0] if len(subset) == 150 else "pooled"
        agreements.append(dict(image=image, **agreement(subset)))
        for method in methods:
            scores.append(dict(image=image, **score(subset, method)))
    return pd.DataFrame(agreements), pd.DataFrame(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify returns without scoring")
    args = parser.parse_args()
    design()
    paths.RATING_RETURNS.mkdir(exist_ok=True)
    ratings = collect(paths.RATING_RETURNS)
    if ratings is None or args.check:
        print("Validation scores deferred.")
        return
    import sklearn
    if sklearn.__version__ != "1.8.0":
        raise SystemExit("Use scikit-learn 1.8.0 for the archived HGB model. See docs/paper/README.md.")
    agreements, scores = evaluate(ratings, s24.build())
    s30 = _import(paths.BASE / "30_decision_rule_analysis.py", "s30")
    _, rule_scores = evaluate(ratings, s30.build(), s30.RULES)
    tables = paths.rgb_drift("tables")
    with TemporaryDirectory(dir=tables) as temp:
        for name, table in (("point_agreement", agreements), ("point_accuracy", scores),
                            ("point_accuracy_decision_rules", rule_scores)):
            table.to_csv(Path(temp) / f"{name}.csv", index=False, lineterminator="\n")
        for path in Path(temp).glob("*.csv"):
            path.replace(tables / path.name)


if __name__ == "__main__":
    main()
